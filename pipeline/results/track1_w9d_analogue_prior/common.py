"""Shared dev04 evaluation harness for W9-D (Track 1 Order Hygiene: Ideas #49 and #50).

Evaluates every change incrementally on top of `wave_d_s4_t1a_v2_t1c` (Wave D + S4 + Track 1A v2 +
Track 1C RECOMMENDED_CONFIG batch delta networking) using the exact `dev04_cube` scoring math,
10,000-rep paired bootstrap 95% CIs, and strict zero-CASMI guards.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import judge
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS

REPORT_SLICES: tuple[str, ...] = (
    "np_0_4",
    "enveda_0_4",
    "timsbench",
    "public_np_0_4",
    "gnps_0_4",
    "np_cho",
    "np_chno",
    "dev_pubchem_only",
    "dev_0_4",
)

AN_WEIGHT = 1.8607  # weight of raw_ana in wave_d_s4 / combiner_v2 (frozen_frag_loss_ana=true)


def paired_diff(
    rr_new: np.ndarray,
    rr_base: np.ndarray,
    mask: np.ndarray,
    *,
    boot: int = judge.BOOT,
    seed: int = judge.BOOT_SEED,
) -> dict[str, Any]:
    """Paired MRR@25 difference with 10,000-rep bootstrap 95% CI and up/down counts."""
    m = np.asarray(mask, dtype=bool)
    a = np.asarray(rr_new, dtype=np.float64)[m]
    b = np.asarray(rr_base, dtype=np.float64)[m]
    n = int(len(a))
    if n == 0:
        return {"n": 0, "base": float("nan"), "new": float("nan"), "diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "up": 0, "down": 0}
    d = a - b
    mean_b = float(b.mean())
    mean_a = float(a.mean())
    mean_d = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    up = int((d > 1e-12).sum())
    down = int((d < -1e-12).sum())
    return {
        "n": n,
        "base": round(mean_b, 6),
        "new": round(mean_a, 6),
        "diff": round(mean_d, 6),
        "lo": round(float(lo), 6),
        "hi": round(float(hi), 6),
        "up": up,
        "down": down,
    }


def summarize_against_base(
    rr_new: dict[str, np.ndarray],
    rr_base: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    has_ref_mask: np.ndarray,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
    extra_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute paired diffs across all mandatory slices + has_ref_twins."""
    out: dict[str, Any] = {}
    all_masks = dict(masks)
    all_masks["np_0_4_has_ref"] = masks["np_0_4"] & has_ref_mask
    all_masks["dev_0_4_has_ref"] = masks["dev_0_4"] & has_ref_mask
    if extra_masks:
        all_masks.update(extra_masks)
    for mode in modes:
        if mode not in rr_new or mode not in rr_base:
            continue
        m_out: dict[str, Any] = {}
        sl_list = list(REPORT_SLICES)
        if mode == "twins":
            sl_list.extend(["np_0_4_has_ref", "dev_0_4_has_ref"])
        if extra_masks:
            sl_list.extend(list(extra_masks.keys()))
        for sl in sl_list:
            m_out[sl] = paired_diff(rr_new[mode], rr_base[mode], all_masks[sl])
        out[mode] = m_out
    return out


def format_diff(d: Mapping[str, Any]) -> str:
    return f"{d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] (+{d['up']}/-{d['down']})"


def score_order_rr(
    mol_arr: np.ndarray,
    n_mol: int,
    tot: np.ndarray,
    frank: np.ndarray,
    is_ans: np.ndarray,
    lib_sim: np.ndarray | None,
    lib_cut: float | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-molecule MRR@25 and 1-based answer place using exact `score.order` tie-breaks."""
    order, _ = judge.score.order(mol_arr, tot, frank, lib_sim, lib_cut if lib_cut is not None else judge.score.CUTOFF)
    # Place of each row within its molecule
    m_ord = mol_arr[order]
    starts = np.searchsorted(m_ord, np.arange(n_mol))
    rr = np.zeros(n_mol, dtype=np.float64)
    places = np.full(n_mol, 999999, dtype=np.int64)
    ans_pos = np.flatnonzero(is_ans[order])
    for pos in ans_pos:
        mi = int(m_ord[pos])
        pl = int(pos - starts[mi] + 1)
        if pl < places[mi]:
            places[mi] = pl
    ok = places <= judge.CUT
    rr[ok] = 1.0 / places[ok]
    return rr, places


class Dev04T1Av2T1CHarness:
    """Loads `dev04_cube`, computes exact `t1a_v2` library scores & `wave_d_s4_t1a_v2_t1c` baseline,
    and caches per-(dataset, mode) state for fast incremental evaluation."""

    def __init__(self, ref: Reference | None = None):
        self.cube_dir = INPUTS / "dev04_cube"
        self.mols_df = pq.read_table(self.cube_dir / "molecules.parquet").to_pandas()
        self.base = pq.read_table(self.cube_dir / "base_candidates.parquet").to_pandas()
        self.mids_all = self.mols_df["molecule_id"].astype(str).tolist()
        self.mid_to_idx = {m: i for i, m in enumerate(self.mids_all)}
        self.masks = judge.build_slice_masks(self.mols_df, tier="dev04")
        self.folds = self.mols_df["fold"].astype(str).to_numpy()
        self.cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
        self.ref = ref if ref is not None else Reference(INPUTS / "isomer_rank" / "reference")

        self.spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=self.cube_dir)
        needed = judge.needed_channels_for_spec(self.spec)
        self.channels = {c: pq.read_table(self.cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}

        self.cache: dict[tuple[str, str], dict[str, Any]] = {}
        self.has_ref_mids: set[str] = set()
        self._build_cache()

    def _build_cache(self) -> None:
        cfg = self.cfg
        ref = self.ref

        def capture_hook(ds: str, ctx: dict[str, Any]):
            mode = ctx["mode"]
            tot_pre_t1c = np.asarray(ctx["tot"], dtype=np.float64).copy()
            mols = list(ctx["mols"])
            mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
            sub = ctx["candidates"]
            is_ans = sub["is_answer"].to_numpy(dtype=bool)
            frank = sub["formula_rank"].to_numpy(np.int64)

            if mode == "nolib":
                lib = None
                eff_cut = ctx["lib_cut"]
                sp = None
                e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
            else:
                keys = sub["key"].astype(str).tolist()
                e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
                key_index = ref.key_index(keys)
                run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
                sp = read_spectra(resolve(run_dir / "spectra"), mols)
                hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
                min_m = int(cfg.library_min_matched)
                e180_mm = int(cfg.e180_high_gate_min_matched)
                per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
                lib, _, _, _ = LM.library_matches(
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
                if mode == "twins":
                    lib_mm1, _, _, _ = LM.library_matches(
                        ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
                        metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                        min_matched_peaks=1, polarity_blend=1.0,
                    )
                    for ci in np.flatnonzero(is_ans & np.isfinite(lib_mm1)):
                        self.has_ref_mids.add(mols[mol_arr[ci]])

            self.cache[(ds, mode)] = {
                "ds": ds,
                "mode": mode,
                "mols": mols,
                "mol_arr": mol_arr,
                "n_mol": len(mols),
                "sub": sub,
                "tot_pre_t1c": tot_pre_t1c,
                "lib": lib,
                "eff_cut": eff_cut,
                "sp": sp,
                "e180_mask": e180_mask,
                "frank": frank,
                "is_ans": is_ans,
            }
            # Run t1c on top so judge.py sees exact wave_d_s4_t1a_v2_t1c
            ctx_t1c = dict(ctx)
            ctx_t1c["tot"] = tot_pre_t1c
            ctx_t1c["lib_sim"] = lib
            ctx_t1c["lib_cut"] = eff_cut
            tot_post_t1c, lib_out, cut_out = BDN.cube_hook_recommended(ds, ctx_t1c)
            self.cache[(ds, mode)]["tot_post_t1c"] = tot_post_t1c
            return tot_post_t1c, lib_out, cut_out

        judge.score_arrangement_on_cube(
            self.mols_df, self.base, self.channels, self.spec, tier="dev04",
            modes=("noref", "twins", "nolib"), hook=capture_hook, cube_dir=self.cube_dir,
        )
        self.has_ref_mask = np.array([m in self.has_ref_mids for m in self.mids_all], dtype=bool)
        self.base_rr, self.base_pl = self.evaluate()

    def evaluate(
        self,
        *,
        tot_delta_by_ds: Mapping[str, np.ndarray] | None = None,
        lib_by_ds_mode: Mapping[tuple[str, str], np.ndarray] | None = None,
        cut_by_ds_mode: Mapping[tuple[str, str], float | np.ndarray] | None = None,
        modes: tuple[str, ...] = ("noref", "twins", "nolib"),
        recompute_t1c: bool = True,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Evaluate modified `tot` / `lib` / `cut` on top of `wave_d_s4_t1a_v2_t1c`."""
        n_all = len(self.mids_all)
        rr_out: dict[str, np.ndarray] = {}
        pl_out: dict[str, np.ndarray] = {}
        for mode in modes:
            rr_m = np.zeros(n_all, dtype=np.float64)
            pl_m = np.full(n_all, 999999, dtype=np.int64)
            for ds in judge.DC.DEV_DATASETS:
                key = (ds, mode)
                if key not in self.cache:
                    continue
                d = self.cache[key]
                has_delta = tot_delta_by_ds is not None and ds in tot_delta_by_ds
                has_lib = lib_by_ds_mode is not None and key in lib_by_ds_mode
                has_cut = cut_by_ds_mode is not None and key in cut_by_ds_mode

                lib = lib_by_ds_mode[key] if has_lib else d["lib"]
                cut = cut_by_ds_mode[key] if has_cut else d["eff_cut"]

                if not has_delta and not has_lib and not has_cut:
                    tot = d["tot_post_t1c"]
                else:
                    tot_pre = d["tot_pre_t1c"] + tot_delta_by_ds[ds] if has_delta else d["tot_pre_t1c"]
                    if recompute_t1c:
                        ctx = {
                            "mode": mode,
                            "mols": d["mols"],
                            "mol_arr": d["mol_arr"],
                            "tot": tot_pre,
                            "lib_sim": lib,
                            "lib_cut": cut,
                            "candidates": d["sub"],
                            "spec": {},
                        }
                        tot, lib, cut = BDN.cube_hook_recommended(ds, ctx)
                    else:
                        tot = tot_pre

                rr_ds, pl_ds = score_order_rr(d["mol_arr"], d["n_mol"], tot, d["frank"], d["is_ans"], lib, cut)
                for i, mid in enumerate(d["mols"]):
                    g = self.mid_to_idx[mid]
                    rr_m[g] = rr_ds[i]
                    pl_m[g] = pl_ds[i]
            rr_out[mode] = rr_m
            pl_out[mode] = pl_m
        return rr_out, pl_out


def make_t1a_v2_t1c_judge_hook(
    *,
    tot_delta_fn: Callable[[str, Mapping[str, Any]], np.ndarray | None] | None = None,
    library_cutoff: float | None = None,
) -> Callable[[str, Mapping[str, Any]], tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]:
    """Build a `judge.py cube --hook` callable for `wave_d_s4_t1a_v2_t1c` + optional overrides."""
    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")
    ref_holder: dict[str, Reference] = {}

    def _hook(ds: str, ctx: Mapping[str, Any]):
        if "casmi" in str(ds).lower():
            raise PermissionError(f"STRICT CASMI LOCK: refused {ds!r}")
        mode = ctx["mode"]
        tot = np.asarray(ctx["tot"], dtype=np.float64).copy()
        if tot_delta_fn is not None:
            delta = tot_delta_fn(ds, ctx)
            if delta is not None:
                tot = tot + delta
        if mode == "nolib":
            lib = None
            eff_cut = ctx["lib_cut"]
        else:
            if "ref" not in ref_holder:
                ref_holder["ref"] = Reference(INPUTS / "isomer_rank" / "reference")
            ref = ref_holder["ref"]
            mols = list(ctx["mols"])
            mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
            sub = ctx["candidates"]
            keys = sub["key"].astype(str).tolist()
            e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
            key_index = ref.key_index(keys)
            run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
            sp = read_spectra(resolve(run_dir / "spectra"), mols)
            hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
            min_m = int(cfg.library_min_matched)
            e180_mm = int(cfg.e180_high_gate_min_matched)
            per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
            lib, _, _, _ = LM.library_matches(
                ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
                metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
                adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
                polarity_blend=float(cfg.library_polarity_blend),
                min_linear_cosine=float(cfg.library_min_linear_cosine),
            )
            cut_val = float(cfg.library_cutoff) if library_cutoff is None else float(library_cutoff)
            eff_cut = LM.effective_library_cutoff(
                cut_val, mol_arr, sp,
                e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
                light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz),
            )
        ctx2 = dict(ctx)
        ctx2["tot"] = tot
        ctx2["lib_sim"] = lib
        ctx2["lib_cut"] = eff_cut
        return BDN.cube_hook_recommended(ds, ctx2)

    return _hook
