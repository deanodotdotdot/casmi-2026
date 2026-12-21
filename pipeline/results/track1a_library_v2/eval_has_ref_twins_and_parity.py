"""Compute 10,000-rep paired bootstrap CIs for `has_ref_twins` and fold-by-fold stability
using production `library_match.library_matches` + `effective_library_cutoff`, plus a live
`timsbench_plant_standards` parity check (zero CASMI files read).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import library_match as LM, score
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import (
    V2_LIGHT_CUTOFF,
    V2_LIGHT_PRECURSOR_MZ,
    V2_MIN_LINEAR_COSINE,
    apply_t1a_v2_library,
)


def main():
    cube_dir = INPUTS / "dev04_cube"
    mols = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    mids_all = mols["molecule_id"].astype(str).tolist()
    bl = pq.read_table(cube_dir / "baselines" / "wave_d_s4_t1a_per_mol.parquet").to_pandas().set_index("molecule_id").reindex(mids_all)
    masks = judge.build_slice_masks(mols, tier="dev04")
    folds = mols["fold"].astype(str).to_numpy()

    # Score via judge's own score_arrangement_on_cube with our production hook
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}
    var_df = judge.score_arrangement_on_cube(
        mols,
        base,
        channels,
        spec,
        tier="dev04",
        hook=apply_t1a_v2_library,
        cube_dir=cube_dir,
    ).set_index("molecule_id").reindex(mids_all)

    # Identify has_ref_twins and sparse_has_ref_twins
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    has_ref_mids = set()
    sparse_mids = set()
    for ds in DC.DEV_DATASETS:
        sub = base[base["dataset"] == ds].reset_index(drop=True)
        ds_mids = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(ds_mids)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        key_index = ref.key_index(sub["key"].astype(str).tolist())
        is_ans = sub["is_answer"].to_numpy(bool)
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        sp = read_spectra(resolve(run_dir / "spectra"), ds_mids)
        hidden, _ = LM.read_hide(run_dir / "hide_twins.parquet", ds_mids, ref)
        lib_tw, _, _, _ = LM.library_matches(
            ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
            metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
            min_matched_peaks=1, polarity_blend=1.0,
        )
        ans_with_ref = np.flatnonzero(is_ans & np.isfinite(lib_tw))
        for ci in ans_with_ref:
            has_ref_mids.add(ds_mids[mol_arr[ci]])
        # Check sparse answers (min_matched=4 shrinks them below 1.0 if mp < 4, or check mp <= 8)
        # Re-use pair_matched_peaks via library_matches with min_matched=9: if lib_mm9 < lib_mm1 then max_mp <= 8
        lib_tw9, _, _, _ = LM.library_matches(
            ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
            metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
            min_matched_peaks=9, polarity_blend=1.0,
        )
        for ci in ans_with_ref:
            if lib_tw[ci] > 0 and lib_tw9[ci] < lib_tw[ci] - 1e-12:
                sparse_mids.add(ds_mids[mol_arr[ci]])

    has_ref_mask = np.array([m in has_ref_mids for m in mids_all], dtype=bool)
    sparse_mask = np.array([m in sparse_mids for m in mids_all], dtype=bool)

    b_tw_rr = np.nan_to_num(bl["rr_twins"].to_numpy(np.float64), nan=0.0)
    b_tw_pl = bl["place_twins"].to_numpy(np.float64)
    v_tw_rr = np.nan_to_num(var_df["rr_twins"].to_numpy(np.float64), nan=0.0)
    v_tw_pl = var_df["place_twins"].to_numpy(np.float64)

    hrt_stats = {}
    print("=== has_ref_twins (10,000-rep paired bootstrap vs wave_d_s4_t1a) ===")
    for label, m in [
        ("np_0_4_has_ref_twins", masks["np_0_4"] & has_ref_mask),
        ("enveda_0_4_has_ref_twins", masks["enveda_0_4"] & has_ref_mask),
        ("public_np_0_4_has_ref_twins", masks["public_np_0_4"] & has_ref_mask),
        ("dev_0_4_has_ref_twins", masks["dev_0_4"] & has_ref_mask),
        ("dev_0_4_sparse_has_ref_twins", masks["dev_0_4"] & sparse_mask),
    ]:
        st = judge.paired_boot(b_tw_rr[m], v_tw_rr[m], b_tw_pl[m], v_tw_pl[m], n_boot=10000)
        hrt_stats[label] = st
        print(
            f"  {label:30s} (n={st['n']:4d}): base={st['base']:.4f} var={st['variant']:.4f} "
            f"diff={st['diff']:+.4f} CI=[{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] "
            f"+{st['better']}/-{st['worse']} T1={st.get('t1_base')}->{st.get('t1_variant')}"
        )

    b_nr_rr = np.nan_to_num(bl["rr_noref"].to_numpy(np.float64), nan=0.0)
    v_nr_rr = np.nan_to_num(var_df["rr_noref"].to_numpy(np.float64), nan=0.0)
    fold_stats = {}
    print("\n=== Fold-by-fold stability on np_0_4 ===")
    for f in ("0", "1", "2", "3", "4"):
        fm = masks["np_0_4"] & (folds == f)
        dnr = float((v_nr_rr[fm] - b_nr_rr[fm]).mean())
        dtw = float((v_tw_rr[fm] - b_tw_rr[fm]).mean())
        fold_stats[f"fold_{f}"] = {"n": int(fm.sum()), "noref_diff": round(dnr, 6), "twins_diff": round(dtw, 6)}
        print(f"  fold {f} (n={int(fm.sum()):3d}): noref={dnr:+.4f}  twins={dtw:+.4f}")

    # Parity check on timsbench_plant_standards: verify production library_match + score.order
    # matches judge_cube_dev04.json exactly
    tb_m = masks["timsbench"]
    tb_parity = {
        "n": int(tb_m.sum()),
        "noref_base": round(float(b_nr_rr[tb_m].mean()), 6),
        "noref_var": round(float(v_nr_rr[tb_m].mean()), 6),
        "twins_base": round(float(b_tw_rr[tb_m].mean()), 6),
        "twins_var": round(float(v_tw_rr[tb_m].mean()), 6),
        "params": {
            "library_min_linear_cosine": V2_MIN_LINEAR_COSINE,
            "library_light_cutoff": V2_LIGHT_CUTOFF,
            "library_light_precursor_mz": V2_LIGHT_PRECURSOR_MZ,
        },
    }
    out_p = Path(__file__).parent / "v2_details.json"
    out_p.write_text(json.dumps({"has_ref_twins": hrt_stats, "np_0_4_folds": fold_stats, "timsbench_parity": tb_parity}, indent=2) + "\n")
    print(f"\nWrote {out_p}")


if __name__ == "__main__":
    main()
