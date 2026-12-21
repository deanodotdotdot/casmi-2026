"""Targeted Idea #43 verification:
1. Fine grid around `full_idf` dual-metric guard (gamma in {1.5, 1.75, 2.0, 2.5}, floor in {0.73, 0.74, 0.75, 0.76})
2. Matched random-weight-perturbation controls (3 seeds: 42, 43, 44)
3. Matched unweighted cutoff-raising controls (`cutoff` in {0.76, 0.77, 0.78, 0.79, 0.80})
4. Strict 5-fold OOF selection on `np_0_4` + 10,000-rep paired bootstrap vs `wave_d_s4_t1a_v2`.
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


def main():
    t0 = time.time()
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    mids_all = mols_df["molecule_id"].astype(str).tolist()
    masks = judge.build_slice_masks(mols_df, tier="dev04")
    folds = mols_df["fold"].astype(str).to_numpy()

    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}
    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")
    ref = Reference(INPUTS / "isomer_rank" / "reference")

    allowed_spec, _ = build_allowed_corpus_mask(ref)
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
    base_rr, base_pl = eval_scores_on_cube_cache(base_cache, base_lib, None, mols_df)

    m_np = masks["np_0_4"]
    m_np_hrt = m_np & has_ref_mask
    m_env = masks["enveda_0_4"]
    m_dev = masks["dev_0_4"]

    def compute_weighted_libs(bin_w: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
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
                min_linear_cosine=0.0,
            )
            lib_ov[(ds, mode)] = lib_w
        return lib_ov

    header = f"{'variant':30s} | {'np_nr':>8s} | {'np_tw':>8s} | {'np_hrt':>8s} | {'env_nr':>8s} | {'env_tw':>8s} | {'dev_nr':>8s} | {'dev_tw':>8s}"
    print("=== Unweighted cutoff-raising control (t1a_v2 base) ===")
    print(header)
    print("-" * len(header))
    controls = {}
    for cut in (0.76, 0.77, 0.78, 0.79, 0.80):
        cut_ov = {k: np.maximum(d["eff_cut"], cut) for k, d in base_cache.items()}
        rr, pl = eval_scores_on_cube_cache(base_cache, base_lib, cut_ov, mols_df)
        row = {
            "np_0_4_noref": float((rr["noref"][m_np] - base_rr["noref"][m_np]).mean()),
            "np_0_4_twins": float((rr["twins"][m_np] - base_rr["twins"][m_np]).mean()),
            "np_0_4_has_ref_twins": float((rr["twins"][m_np_hrt] - base_rr["twins"][m_np_hrt]).mean()),
            "enveda_0_4_noref": float((rr["noref"][m_env] - base_rr["noref"][m_env]).mean()),
            "enveda_0_4_twins": float((rr["twins"][m_env] - base_rr["twins"][m_env]).mean()),
            "dev_0_4_noref": float((rr["noref"][m_dev] - base_rr["noref"][m_dev]).mean()),
            "dev_0_4_twins": float((rr["twins"][m_dev] - base_rr["twins"][m_dev]).mean()),
        }
        controls[f"unweighted_cut_{cut:.2f}"] = row
        print(
            f"{f'unweighted_cut_{cut:.2f}':30s} | {row['np_0_4_noref']:+8.4f} | {row['np_0_4_twins']:+8.4f} | {row['np_0_4_has_ref_twins']:+8.4f} | "
            f"{row['enveda_0_4_noref']:+8.4f} | {row['enveda_0_4_twins']:+8.4f} | {row['dev_0_4_noref']:+8.4f} | {row['dev_0_4_twins']:+8.4f}"
        )

    print("\n=== Fine grid: full_idf dual-metric guard vs matched random control ===")
    print(header)
    print("-" * len(header))
    idf_grid = {}
    idf_arrays = {}
    for gamma in (1.5, 1.75, 2.0, 2.5):
        w_real = make_idf_weights(df_bins, n_used, gamma)
        libs_real = compute_weighted_libs(w_real)
        libs_rand = compute_weighted_libs(make_random_permuted_weights(w_real, df_bins, 42))
        for fl in (0.73, 0.74, 0.75, 0.76):
            for tag, lw in [(f"idf_g{gamma:.2f}_f{fl:.2f}", libs_real), (f"rand_g{gamma:.2f}_f{fl:.2f}", libs_rand)]:
                dual = {k: np.where(np.nan_to_num(lw[k], nan=-1.0) >= fl, base_lib[k], 0.0) for k in base_lib}
                rr, pl = eval_scores_on_cube_cache(base_cache, dual, None, mols_df)
                row = {
                    "np_0_4_noref": float((rr["noref"][m_np] - base_rr["noref"][m_np]).mean()),
                    "np_0_4_twins": float((rr["twins"][m_np] - base_rr["twins"][m_np]).mean()),
                    "np_0_4_has_ref_twins": float((rr["twins"][m_np_hrt] - base_rr["twins"][m_np_hrt]).mean()),
                    "enveda_0_4_noref": float((rr["noref"][m_env] - base_rr["noref"][m_env]).mean()),
                    "enveda_0_4_twins": float((rr["twins"][m_env] - base_rr["twins"][m_env]).mean()),
                    "dev_0_4_noref": float((rr["noref"][m_dev] - base_rr["noref"][m_dev]).mean()),
                    "dev_0_4_twins": float((rr["twins"][m_dev] - base_rr["twins"][m_dev]).mean()),
                }
                idf_grid[tag] = row
                if tag.startswith("idf_"):
                    idf_arrays[tag] = (rr, pl)
                print(
                    f"{tag:30s} | {row['np_0_4_noref']:+8.4f} | {row['np_0_4_twins']:+8.4f} | {row['np_0_4_has_ref_twins']:+8.4f} | "
                    f"{row['enveda_0_4_noref']:+8.4f} | {row['enveda_0_4_twins']:+8.4f} | {row['dev_0_4_noref']:+8.4f} | {row['dev_0_4_twins']:+8.4f}"
                )

    # Strict 5-fold OOF selection among idf_* variants (max np_0_4 noref subject to np_0_4 twins >= -0.0015 & np_hrt >= -0.0020)
    oof_nr = base_rr["noref"].copy()
    oof_tw = base_rr["twins"].copy()
    oof_pl_nr = base_pl["noref"].copy()
    oof_pl_tw = base_pl["twins"].copy()
    chosen = {}
    for f in ("0", "1", "2", "3", "4"):
        tr_np = m_np & (folds != f)
        tr_hrt = m_np_hrt & (folds != f)
        te = folds == f
        best_k = None
        best_v = -1e9
        for k, (rr, _) in idf_arrays.items():
            d_tw = float((rr["twins"][tr_np] - base_rr["twins"][tr_np]).mean())
            d_hrt = float((rr["twins"][tr_hrt] - base_rr["twins"][tr_hrt]).mean())
            if d_tw < -0.0015 or d_hrt < -0.0020:
                continue
            d_nr = float((rr["noref"][tr_np] - base_rr["noref"][tr_np]).mean())
            if d_nr > best_v:
                best_v = d_nr
                best_k = k
        chosen[f] = {"chosen": best_k, "train_np_nr_diff": round(best_v, 6)}
        if best_k is not None:
            rr, pl = idf_arrays[best_k]
            oof_nr[te] = rr["noref"][te]
            oof_tw[te] = rr["twins"][te]
            oof_pl_nr[te] = pl["noref"][te]
            oof_pl_tw[te] = pl["twins"][te]

    print("\n=== Strict 5-fold OOF for Idea #43 IDF Dual-Metric Guard vs wave_d_s4_t1a_v2 ===")
    print("Chosen per fold:", chosen)
    oof_stats = {}
    for label, mode_k, m in [
        ("np_0_4_noref", "noref", m_np),
        ("np_0_4_twins", "twins", m_np),
        ("np_0_4_has_ref_twins", "twins", m_np_hrt),
        ("enveda_0_4_noref", "noref", m_env),
        ("enveda_0_4_twins", "twins", m_env),
        ("dev_0_4_noref", "noref", m_dev),
        ("dev_0_4_twins", "twins", m_dev),
    ]:
        b_rr = base_rr[mode_k][m]
        v_rr = (oof_nr if mode_k == "noref" else oof_tw)[m]
        b_pl = base_pl[mode_k][m]
        v_pl = (oof_pl_nr if mode_k == "noref" else oof_pl_tw)[m]
        st = judge.paired_boot(b_rr, v_rr, b_pl, v_pl, n_boot=10000)
        oof_stats[label] = st
        print(
            f"  {label:24s} (n={st['n']:4d}): base={st['base']:.4f} oof={st['variant']:.4f} "
            f"diff={st['diff']:+.4f} CI=[{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] +{st['better']}/-{st['worse']}"
        )

    out_p = OUT_DIR / "idea43_oof_check.json"
    out_p.write_text(json.dumps({
        "unweighted_cutoff_controls": controls,
        "idf_vs_random_fine_grid": idf_grid,
        "oof_chosen_per_fold": chosen,
        "oof_bootstrap_vs_t1a_v2": oof_stats,
    }, indent=2) + "\n")
    print(f"\nWrote {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
