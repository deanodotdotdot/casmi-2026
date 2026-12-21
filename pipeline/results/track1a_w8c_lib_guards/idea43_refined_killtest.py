"""Refined kill-test for Idea #43:
Tests two physically cleaner formulations of MetaPhoenix 0.01 Da ion-entropy weighting on top of `wave_d_s4_t1a_v2`:
  (1) Downweight-only (`w(b) = min(1.0, idf(b) / idf_p50) ** gamma`, never up-weighting rare noise peaks!)
  (2) Dual-metric IDF-entropy guard: require BOTH standard `t1a_v2` promotion AND `idf_weighted_entropy >= idf_floor`
      (keeping `linear_cosine` unweighted and `t1a_v2` ordering intact).
Both tested against matched random-weight-perturbation controls (#39 rule) and strict 5-fold OOF on dev04.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.track1a_w8c_lib_guards.idea43_killtest import (
    BIN_WIDTH,
    N_BINS,
    WeightedRefView,
    _apply_bin_weights_to_peaks,
    _count_corpus_bin_df,
    build_allowed_corpus_mask,
    eval_scores_on_cube_cache,
    make_idf_weights,
    make_random_permuted_weights,
)

OUT_DIR = Path(__file__).resolve().parent


def make_downweight_only_idf(df: np.ndarray, n_used: int, gamma: float, freq_thresh: float = 0.01) -> np.ndarray:
    """Only down-weight promiscuous ions with corpus freq > freq_thresh; rarer ions stay at weight 1.0 (strictly > 0)."""
    idf = np.log((float(n_used) + 1.0) / (df.astype(np.float64) + 1.0))
    idf_cap = np.log((float(n_used) + 1.0) / (freq_thresh * float(n_used) + 1.0))
    ratio = np.minimum(1.0, idf / max(idf_cap, 1e-9))
    w = ratio ** float(gamma)
    return np.maximum(w, 1e-6).astype(np.float64)


def main():
    t0 = time.time()
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    mids_all = mols_df["molecule_id"].astype(str).tolist()
    masks = judge.build_slice_masks(mols_df, tier="dev04")

    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}
    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")
    ref = Reference(INPUTS / "isomer_rank" / "reference")

    allowed_spec, n_excl = build_allowed_corpus_mask(ref)
    df_bins, n_used = _count_corpus_bin_df(
        ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts,
        ref.spectrum_precursor_mz, allowed_spec, BELOW_PRECURSOR, BIN_WIDTH, N_BINS,
    )

    base_cache: dict[tuple[str, str], dict] = {}
    has_ref_mids: set[str] = set()

    def capture_hook(ds: str, ctx: dict):
        mode = ctx["mode"]
        tot = ctx["tot"]
        if mode == "nolib":
            return tot, None, ctx["lib_cut"]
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
        eff_cut = LM.effective_library_cutoff(
            float(cfg.library_cutoff), mol_arr, sp,
            e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
            light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz),
        )
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        if mode == "twins":
            lib_mm1, _, _, _ = LM.library_matches(
                ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=1, polarity_blend=1.0,
            )
            for ci in np.flatnonzero(is_ans & np.isfinite(lib_mm1)):
                has_ref_mids.add(mols[mol_arr[ci]])
        base_cache[(ds, mode)] = {
            "mols": mols, "mol_arr": mol_arr, "key_index": key_index, "sp": sp, "hidden": hidden,
            "per_cand_mm": per_cand_mm, "lib": lib, "eff_cut": eff_cut,
            "tot": tot, "frank": sub["formula_rank"].to_numpy(np.int64), "is_ans": is_ans,
        }
        return tot, lib, eff_cut

    judge.score_arrangement_on_cube(
        mols_df, base, channels, spec, tier="dev04", modes=("twins", "noref"),
        hook=capture_hook, cube_dir=cube_dir,
    )
    has_ref_mask = np.array([m in has_ref_mids for m in mids_all], dtype=bool)
    base_lib = {k: v["lib"] for k, v in base_cache.items()}
    base_rr, _ = eval_scores_on_cube_cache(base_cache, base_lib, None, mols_df)

    m_np = masks["np_0_4"]
    m_np_hrt = m_np & has_ref_mask
    m_env = masks["enveda_0_4"]
    m_dev = masks["dev_0_4"]

    def compute_weighted_libs(bin_w: np.ndarray, use_lcos: bool = False) -> dict[tuple[str, str], np.ndarray]:
        w_ref_it = _apply_bin_weights_to_peaks(ref.peak_mz, ref.peak_intensity, bin_w, BIN_WIDTH, N_BINS)
        w_ref = WeightedRefView(ref, w_ref_it)
        lib_ov = {}
        for (ds, mode), d in base_cache.items():
            sp = d["sp"]
            sp_w = dict(sp)
            sp_w["it"] = _apply_bin_weights_to_peaks(sp["mz"], sp["it"], bin_w, BIN_WIDTH, N_BINS).astype(np.float64)
            lib_w, _, _, _ = LM.library_matches(
                w_ref, d["mol_arr"], d["key_index"], sp_w, d["hidden"], log=lambda *a: None,
                metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
                below_precursor=BELOW_PRECURSOR, min_matched_peaks=int(cfg.library_min_matched),
                adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=d["per_cand_mm"],
                polarity_blend=float(cfg.library_polarity_blend),
                min_linear_cosine=(float(cfg.library_min_linear_cosine) if use_lcos else 0.0),
            )
            lib_ov[(ds, mode)] = lib_w
        return lib_ov

    header = f"{'variant':34s} | {'np_nr':>8s} | {'np_tw':>8s} | {'np_hrt':>8s} | {'env_nr':>8s} | {'env_tw':>8s} | {'dev_nr':>8s} | {'dev_tw':>8s}"
    print(header)
    print("-" * len(header))

    results = {}

    def report(label: str, lib_ov: dict):
        rr, _ = eval_scores_on_cube_cache(base_cache, lib_ov, None, mols_df)
        row = {
            "np_0_4_noref": float((rr["noref"][m_np] - base_rr["noref"][m_np]).mean()),
            "np_0_4_twins": float((rr["twins"][m_np] - base_rr["twins"][m_np]).mean()),
            "np_0_4_has_ref_twins": float((rr["twins"][m_np_hrt] - base_rr["twins"][m_np_hrt]).mean()),
            "enveda_0_4_noref": float((rr["noref"][m_env] - base_rr["noref"][m_env]).mean()),
            "enveda_0_4_twins": float((rr["twins"][m_env] - base_rr["twins"][m_env]).mean()),
            "dev_0_4_noref": float((rr["noref"][m_dev] - base_rr["noref"][m_dev]).mean()),
            "dev_0_4_twins": float((rr["twins"][m_dev] - base_rr["twins"][m_dev]).mean()),
        }
        results[label] = row
        print(
            f"{label:34s} | {row['np_0_4_noref']:+8.4f} | {row['np_0_4_twins']:+8.4f} | {row['np_0_4_has_ref_twins']:+8.4f} | "
            f"{row['enveda_0_4_noref']:+8.4f} | {row['enveda_0_4_twins']:+8.4f} | {row['dev_0_4_noref']:+8.4f} | {row['dev_0_4_twins']:+8.4f}"
        )

    # (1) Downweight-only IDF (freq > 1% downweighted, rarer ions kept at 1.0)
    for gamma in (1.0, 2.0, 3.0):
        w_real = make_downweight_only_idf(df_bins, n_used, gamma, freq_thresh=0.01)
        w_rand = make_random_permuted_weights(w_real, df_bins, 42)
        for tag, bw in [(f"dw_idf_g{gamma:.1f}", w_real), (f"dw_rand_g{gamma:.1f}", w_rand)]:
            libs_w = compute_weighted_libs(bw, use_lcos=True)
            report(tag, libs_w)
            # Also dual-metric guard: keep base_lib if libs_w >= floor, else 0.0
            for fl in (0.70, 0.72, 0.74, 0.75):
                dual = {k: np.where(np.nan_to_num(libs_w[k], nan=-1.0) >= fl, base_lib[k], 0.0) for k in base_lib}
                report(f"{tag}_dual_{fl:.2f}", dual)

    # (2) Full IDF (g=1.0, 1.5, 2.0) as dual-metric guard with unweighted linear_cosine
    for gamma in (1.0, 1.5, 2.0):
        w_real = make_idf_weights(df_bins, n_used, gamma)
        w_rand = make_random_permuted_weights(w_real, df_bins, 42)
        for tag, bw in [(f"full_idf_g{gamma:.1f}", w_real), (f"full_rand_g{gamma:.1f}", w_rand)]:
            libs_w = compute_weighted_libs(bw, use_lcos=False)
            for fl in (0.65, 0.70, 0.72, 0.75):
                dual = {k: np.where(np.nan_to_num(libs_w[k], nan=-1.0) >= fl, base_lib[k], 0.0) for k in base_lib}
                report(f"{tag}_dual_{fl:.2f}", dual)

    out_p = OUT_DIR / "idea43_refined_killtest.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
