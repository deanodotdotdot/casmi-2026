"""Shared dev04 evaluation harness for W10-D (Ideas #67 and #68: Energy-Matched Reference Blending
and Same-Formula Distinct-Scaffold k-th Isomer Library Promiscuity Guard).

Evaluates every change incrementally on top of `wave_d_s4_t1a_v2_t1c` (and optionally with the
W9-G `metasci_clean.parquet` reference overlay) using the exact `dev04_cube` scoring math,
10,000-rep paired bootstrap 95% CIs, strict 5-fold OOF selection, and zero-CASMI guards.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline import config as CFG
from pipeline.evaluation import judge
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.track1_w9d_analogue_prior.common import (
    REPORT_SLICES,
    format_diff,
    paired_diff,
    score_order_rr,
    summarize_against_base,
)

METASCI_PARQUET = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
FOLDS: tuple[str, ...] = ("0", "1", "2", "3", "4")


def parse_ce_stats(ce_list) -> tuple[float, float, float]:
    """Parse `collision_energy_ev` (list/array/scalar or None) into `(mean_ev, min_ev, max_ev)`.
    Returns `(nan, nan, nan)` if empty, null, or no finite positive values."""
    if ce_list is None or isinstance(ce_list, bool):
        return (np.nan, np.nan, np.nan)
    vals: list[float] = []
    if isinstance(ce_list, (list, tuple, np.ndarray)):
        for x in ce_list:
            if x is None or isinstance(x, bool):
                continue
            try:
                fx = float(x)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fx) and fx > 0.0:
                vals.append(fx)
    else:
        try:
            fx = float(ce_list)
            if np.isfinite(fx) and fx > 0.0:
                vals.append(fx)
        except (TypeError, ValueError):
            pass
    if not vals:
        return (np.nan, np.nan, np.nan)
    return (float(np.mean(vals)), float(np.min(vals)), float(np.max(vals)))


def read_query_energies(path: Path, molecules: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read per-spectrum `(ce_mean, ce_min, ce_max)` aligned with `read_spectra(path, molecules, ranker_columns=False)`."""
    names = pq.read_schema(path).names
    has_ce = "collision_energy_ev" in names
    cols = ["molecule_id", "adduct"] + (["collision_energy_ev"] if has_ce else [])
    t = pq.read_table(path, columns=cols, filters=[("molecule_id", "in", list(molecules))] if molecules else None)
    pos = {m: i for i, m in enumerate(molecules)}
    mids = t.column("molecule_id").to_pylist()
    adducts = t.column("adduct").to_pylist()
    ce_col = t.column("collision_energy_ev").to_pylist() if has_ce else [None] * t.num_rows
    means, mins, maxs = [], [], []
    for mid, a, en in zip(mids, adducts, ce_col):
        if mid not in pos:
            continue
        if norm_adduct(a) not in ADDUCTS:
            continue
        mu, lo, hi = parse_ce_stats(en)
        means.append(mu)
        mins.append(lo)
        maxs.append(hi)
    return (
        np.asarray(means, dtype=np.float64),
        np.asarray(mins, dtype=np.float64),
        np.asarray(maxs, dtype=np.float64),
    )


def load_reference_energies(ref: Reference) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load `(ref_ce_mean, ref_ce_min, ref_ce_max)` aligned with `ref.spectrum_observation_key`
    from `combined.parquet` (and any overlaid `metasci_clean.parquet`, whose CE is all null)."""
    t0 = time.time()
    t = pq.read_table(COMBINED_PARQUET, columns=["observation_key", "collision_energy_ev"])
    obs_list = t.column("observation_key").to_pylist()
    ce_col = t.column("collision_energy_ev").to_pylist()
    rows = ref.spectra_of_observation_keys(obs_list)
    ref_mean = np.full(ref.n, np.nan, dtype=np.float64)
    ref_min = np.full(ref.n, np.nan, dtype=np.float64)
    ref_max = np.full(ref.n, np.nan, dtype=np.float64)
    for r, en in zip(rows, ce_col):
        if r < 0 or en is None or len(en) == 0:
            continue
        mu, lo, hi = parse_ce_stats(en)
        ref_mean[r] = mu
        ref_min[r] = lo
        ref_max[r] = hi
    n_ok = int(np.isfinite(ref_mean).sum())
    print(f"Loaded reference CEs: {n_ok:,}/{ref.n:,} ({n_ok / max(ref.n, 1):.1%}) finite in {time.time() - t0:.1f}s", flush=True)
    return ref_mean, ref_min, ref_max


def compute_library_pairs(
    ref: Reference,
    mol: np.ndarray,
    key_index: np.ndarray,
    spectra: dict,
    hidden: np.ndarray | None,
    *,
    metric: str,
    cross_adduct: bool,
    below_precursor: float,
    min_matched_peaks: int,
    per_candidate_min_matched: np.ndarray | None,
    min_linear_cosine: float,
) -> dict[str, np.ndarray]:
    """Mirror `library_match.library_matches` pair expansion and `_pair_metric`, returning raw pair arrays
    so energy-matched blending can be swept instantaneously without recomputing spectral similarities."""
    n = len(mol)
    cand = np.flatnonzero(key_index >= 0)
    smol = spectra["mol"]
    n_qspec = len(smol)
    qprec = np.asarray(spectra["precursor_mz"], np.float64) if "precursor_mz" in spectra else np.full(n_qspec, np.nan, np.float64)
    order = np.argsort(smol, kind="stable")
    n_mol = int(max(mol.max() if n else -1, smol.max() if n_qspec else -1)) + 1
    per = np.bincount(smol, minlength=n_mol)
    first = np.r_[0, np.cumsum(per)][:-1]
    acode = np.array([ref.adduct_code.get(a, -1) for a in spectra["adduct"]], np.int64)
    k = per[mol[cand]]
    base_cand = np.repeat(cand, k)
    base_spec = order[np.repeat(first[mol[cand]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]

    def expand_groups(ic, ispec, ref_acodes):
        start, stop = ref.groups(key_index[ic], ref_acodes)
        has = stop > start
        ic, ispec, start, stop = ic[has], ispec[has], start[has], stop[has]
        m = stop - start
        if len(m) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
        pi = np.repeat(np.arange(len(ic)), m)
        pr = np.repeat(start, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))
        pc_arr, ps_arr = ic[pi], ispec[pi]
        if hidden is not None and len(pr):
            shown = ~np.isin(mol[pc_arr] * ref.n + pr, hidden)
            pc_arr, ps_arr, pr = pc_arr[shown], ps_arr[shown], pr[shown]
        return pc_arr, ps_arr, pr

    ec, es, er = expand_groups(base_cand, base_spec, acode[base_spec])
    if cross_adduct and len(base_spec):
        compat = np.array([ref.adduct_code.get(LM.COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in spectra["adduct"]], np.int64)
        cc, cs, cr = expand_groups(base_cand, base_spec, compat[base_spec])
    else:
        cc, cs, cr = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)

    mm_e = per_candidate_min_matched[ec] if per_candidate_min_matched is not None else min_matched_peaks
    mm_c = per_candidate_min_matched[cc] if per_candidate_min_matched is not None else min_matched_peaks
    sim_e = LM._pair_metric(
        es, er, spectra["mz"], spectra["it"], spectra["off"], qprec,
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        metric, below_precursor, False, mm_e, min_linear_cosine=min_linear_cosine,
    )
    sim_c = LM._pair_metric(
        cs, cr, spectra["mz"], spectra["it"], spectra["off"], qprec,
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
        metric, below_precursor, True, mm_c, min_linear_cosine=min_linear_cosine,
    )
    all_c = np.concatenate([ec, cc]) if len(cr) else ec
    all_s = np.concatenate([es, cs]) if len(cr) else es
    all_r = np.concatenate([er, cr]) if len(cr) else er
    all_sim = np.concatenate([sim_e, sim_c]) if len(cr) else sim_e
    q_pol = LM._adduct_polarities(spectra["adduct"])
    return {
        "all_c": all_c,
        "all_s": all_s,
        "all_r": all_r,
        "all_sim": all_sim,
        "q_pol": q_pol,
    }


def reduce_pairs_with_ce_blend(
    n: int,
    pairs: dict[str, np.ndarray],
    *,
    polarity_blend: float,
    w_ce: float = 1.0,
    matched_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Reduce `(all_c, all_s, all_sim)` to per-candidate `lib` with optional per-polarity CE blending.

    When `w_ce == 1.0` or `matched_mask is None`, produces bit-for-bit identical output to
    `library_match.library_matches`.
    When `w_ce < 1.0`, within each polarity group (+1, -1, 0):
      - If a candidate has >= 1 pair with `matched_mask == True`, replace its polarity max with
        `w_ce * top_pol_all + (1 - w_ce) * top_pol_matched`.
      - Otherwise leave its polarity max BIT-FOR-BIT UNTOUCHED.
    Then apply `polarity_blend` across (+1, -1) identically to `library_matches`.
    """
    lib = np.full(n, np.nan, dtype=np.float64)
    all_c = pairs["all_c"]
    all_s = pairs["all_s"]
    all_sim = pairs["all_sim"]
    if len(all_sim) == 0:
        return lib, 0

    pb = float(polarity_blend)
    w = float(w_ce)
    n_blended = 0

    if pb < 1.0:
        p_pol = pairs["q_pol"][all_s]
        tops: dict[int, np.ndarray] = {}
        blended_any = np.zeros(n, dtype=bool)
        for pol in (1, -1, 0):
            pm = p_pol == pol
            top_p = np.full(n, -np.inf, dtype=np.float64)
            if pm.any():
                np.fmax.at(top_p, all_c[pm], all_sim[pm])
                if w < 1.0 and matched_mask is not None:
                    pm_ce = pm & matched_mask
                    if pm_ce.any():
                        top_ce = np.full(n, -np.inf, dtype=np.float64)
                        np.fmax.at(top_ce, all_c[pm_ce], all_sim[pm_ce])
                        has_ce = np.isfinite(top_ce)
                        if has_ce.any():
                            top_p = np.where(has_ce, w * top_p + (1.0 - w) * top_ce, top_p)
                            blended_any |= has_ce
            tops[pol] = top_p
        top_pos, top_neg, top_unk = tops[1], tops[-1], tops[0]
        top = np.fmax(np.fmax(top_pos, top_neg), top_unk)
        has_both = np.isfinite(top_pos) & np.isfinite(top_neg)
        if has_both.any():
            sp = np.where(has_both, top_pos, 0.0)
            sn = np.where(has_both, top_neg, 0.0)
            blended = pb * np.maximum(sp, sn) + (1.0 - pb) * np.minimum(sp, sn)
            top = np.where(has_both, np.fmax(blended, top_unk), top)
        n_blended = int(blended_any.sum())
    else:
        top = np.full(n, -np.inf, dtype=np.float64)
        np.fmax.at(top, all_c, all_sim)
        if w < 1.0 and matched_mask is not None and matched_mask.any():
            top_ce = np.full(n, -np.inf, dtype=np.float64)
            np.fmax.at(top_ce, all_c[matched_mask], all_sim[matched_mask])
            has_ce = np.isfinite(top_ce)
            if has_ce.any():
                top = np.where(has_ce, w * top + (1.0 - w) * top_ce, top)
                n_blended = int(has_ce.sum())

    got = np.isfinite(top)
    lib[got] = top[got]
    return lib, n_blended


class W10DDev04Harness:
    """Extends dev04 `wave_d_s4_t1a_v2_t1c` evaluation with cached raw library pairs, query/ref CEs,
    and optional W9-G `metasci_clean.parquet` reference overlay."""

    def __init__(self, *, use_metasci: bool = False):
        self.use_metasci = bool(use_metasci)
        self.cube_dir = INPUTS / "dev04_cube"
        self.mols_df = pq.read_table(self.cube_dir / "molecules.parquet").to_pandas()
        self.base = pq.read_table(self.cube_dir / "base_candidates.parquet").to_pandas()
        self.mids_all = self.mols_df["molecule_id"].astype(str).tolist()
        self.mid_to_idx = {m: i for i, m in enumerate(self.mids_all)}
        self.masks = judge.build_slice_masks(self.mols_df, tier="dev04")
        self.folds = self.mols_df["fold"].astype(str).to_numpy()
        self.cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c")

        ref = Reference(INPUTS / "isomer_rank" / "reference")
        if self.use_metasci:
            ref = ref.with_extra_parquet(METASCI_PARQUET)
        self.ref = ref
        self.ref_ce_mean, self.ref_ce_min, self.ref_ce_max = load_reference_energies(self.ref)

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
            e180_mask = sub["e180_mask"].to_numpy(dtype=bool)

            if mode == "nolib":
                lib = None
                eff_cut = ctx["lib_cut"]
                sp = None
                pairs = None
                q_ce_mean = q_ce_min = q_ce_max = None
            else:
                keys = sub["key"].astype(str).tolist()
                key_index = ref.key_index(keys)
                run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
                sp_path = resolve(run_dir / "spectra")
                sp = read_spectra(sp_path, mols)
                q_ce_mean, q_ce_min, q_ce_max = read_query_energies(sp_path, mols)
                assert len(q_ce_mean) == len(sp["mol"]), f"CE length mismatch on {ds}: {len(q_ce_mean)} vs {len(sp['mol'])}"
                hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
                min_m = int(cfg.library_min_matched)
                e180_mm = int(cfg.e180_high_gate_min_matched)
                per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
                pairs = compute_library_pairs(
                    ref, mol_arr, key_index, sp, hidden,
                    metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
                    below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
                    per_candidate_min_matched=per_cand_mm,
                    min_linear_cosine=float(cfg.library_min_linear_cosine),
                )
                lib, _ = reduce_pairs_with_ce_blend(
                    len(mol_arr), pairs, polarity_blend=float(cfg.library_polarity_blend), w_ce=1.0, matched_mask=None
                )
                # Verify bit-exact parity with LM.library_matches on first dataset
                if ds == "enveda_natural_products" and mode == "noref":
                    lib_ref, _, _, _ = LM.library_matches(
                        ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
                        metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
                        below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m,
                        adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
                        polarity_blend=float(cfg.library_polarity_blend),
                        min_linear_cosine=float(cfg.library_min_linear_cosine),
                    )
                    assert np.array_equal(lib, lib_ref, equal_nan=True), "Parity mismatch between reduce_pairs_with_ce_blend(w=1.0) and library_matches!"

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
                "pairs": pairs,
                "q_ce_mean": q_ce_mean,
                "q_ce_min": q_ce_min,
                "q_ce_max": q_ce_max,
                "e180_mask": e180_mask,
                "frank": frank,
                "is_ans": is_ans,
            }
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
        lib_by_ds_mode: Mapping[tuple[str, str], np.ndarray] | None = None,
        cut_by_ds_mode: Mapping[tuple[str, str], float | np.ndarray] | None = None,
        modes: tuple[str, ...] = ("noref", "twins", "nolib"),
        recompute_t1c: bool = True,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Evaluate modified `lib` / `cut` on top of `wave_d_s4_t1a_v2_t1c`."""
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
                has_lib = lib_by_ds_mode is not None and key in lib_by_ds_mode
                has_cut = cut_by_ds_mode is not None and key in cut_by_ds_mode

                lib = lib_by_ds_mode[key] if has_lib else d["lib"]
                cut = cut_by_ds_mode[key] if has_cut else d["eff_cut"]

                if not has_lib and not has_cut:
                    tot = d["tot_post_t1c"]
                else:
                    tot_pre = d["tot_pre_t1c"]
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
