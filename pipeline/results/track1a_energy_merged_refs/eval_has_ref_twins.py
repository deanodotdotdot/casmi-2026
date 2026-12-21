"""`has_ref_twins`, fold-by-fold diffs and the molecules that moved, for energy-merged composite references against
`wave_d_s4_t1a_v2` (folds 0-4; no CASMI file read). The same definitions as
`pipeline/results/track1a_library_v2/eval_has_ref_twins_and_parity.py`: a molecule is `has_ref_twins` when its answer
keeps a visible reference spectrum with its twins hidden (entropy, min_matched 1, pure max). The variant is scored with
the judge's own `score_arrangement_on_cube` and the experiment's hook; the baseline is the frozen `wave_d_s4_t1a_v2`
of the writable cube copy (`judge.py freeze-baseline`, see README.md).

  .venv/bin/python -I pipeline/results/track1a_energy_merged_refs/eval_has_ref_twins.py --cube build/dev04_cube
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra, resolve  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1a_energy_merged_refs.emr_cube_hook import apply_v2_emr_library  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cube", type=Path, default=OUT / "dev04_cube")
    ap.add_argument("--baseline", default="wave_d_s4_t1a_v2")
    ap.add_argument("--out", type=Path, default=HERE / "emr_details.json")
    a = ap.parse_args()
    cube_dir = a.cube
    mols = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    mids_all = mols["molecule_id"].astype(str).tolist()
    bl = pq.read_table(cube_dir / "baselines" / f"{a.baseline}_per_mol.parquet").to_pandas().set_index("molecule_id").reindex(mids_all)
    masks = judge.build_slice_masks(mols, tier="dev04")
    folds = mols["fold"].astype(str).to_numpy()
    ds_of = mols["dataset"].astype(str).to_numpy()

    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    spec["hook_counts_out"] = str(OUT / "emr_hook_counts_details.json")
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in judge.needed_channels_for_spec(spec)}
    var_df = judge.score_arrangement_on_cube(mols, base, channels, spec, tier="dev04", hook=apply_v2_emr_library, cube_dir=cube_dir)
    var_df = var_df.set_index("molecule_id").reindex(mids_all)

    ref = Reference(INPUTS / "isomer_rank" / "reference")
    has_ref_mids: set[str] = set()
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
        lib_tw, _, _, _ = LM.library_matches(ref, mol_arr, key_index, sp, hidden, log=lambda *x: None, metric="entropy", cross_adduct=True,
                                             below_precursor=BELOW_PRECURSOR, min_matched_peaks=1, polarity_blend=1.0)
        for ci in np.flatnonzero(is_ans & np.isfinite(lib_tw)):
            has_ref_mids.add(ds_mids[mol_arr[ci]])
    has_ref = np.array([m in has_ref_mids for m in mids_all], bool)

    out: dict = {"baseline": a.baseline, "variant": "wave_d_s4_t1a_v2 + energy-merged composite references", "has_ref_twins": {}, "np_0_4_folds": {}, "moved": {}}
    rr = {(w, m): np.nan_to_num(df[f"rr_{m}"].to_numpy(np.float64), nan=0.0) for w, df in (("b", bl), ("v", var_df)) for m in ("noref", "twins")}
    pl = {(w, m): df[f"place_{m}"].to_numpy(np.float64) for w, df in (("b", bl), ("v", var_df)) for m in ("noref", "twins")}
    for label, m in [("np_0_4_has_ref_twins", masks["np_0_4"] & has_ref), ("enveda_0_4_has_ref_twins", masks["enveda_0_4"] & has_ref),
                     ("public_np_0_4_has_ref_twins", masks["public_np_0_4"] & has_ref), ("dev_0_4_has_ref_twins", masks["dev_0_4"] & has_ref)]:
        st = judge.paired_boot(rr[("b", "twins")][m], rr[("v", "twins")][m], pl[("b", "twins")][m], pl[("v", "twins")][m], n_boot=10000)
        out["has_ref_twins"][label] = st
        print(f"  {label:30s} n={st['n']:4d} base={st['base']:.4f} var={st['variant']:.4f} diff={st['diff']:+.4f} "
              f"CI=[{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] +{st['better']}/-{st['worse']}")
    for f in ("0", "1", "2", "3", "4"):
        fm = masks["np_0_4"] & (folds == f)
        out["np_0_4_folds"][f"fold_{f}"] = {"n": int(fm.sum()), "noref_diff": round(float((rr[("v", "noref")][fm] - rr[("b", "noref")][fm]).mean()), 6),
                                            "twins_diff": round(float((rr[("v", "twins")][fm] - rr[("b", "twins")][fm]).mean()), 6)}
    dev = masks["dev_0_4"]
    for mode in ("noref", "twins"):
        d = rr[("v", mode)] - rr[("b", mode)]
        idx = np.flatnonzero(dev & (np.abs(d) > 1e-12))
        out["moved"][mode] = [{"molecule_id": mids_all[i], "dataset": ds_of[i], "place_v2": None if not np.isfinite(pl[("b", mode)][i]) else int(pl[("b", mode)][i]),
                               "place_with_composites": None if not np.isfinite(pl[("v", mode)][i]) else int(pl[("v", mode)][i]),
                               "rr_diff": round(float(d[i]), 4), "has_ref_twins": bool(has_ref[i])} for i in idx]
        print(mode, "moved:", out["moved"][mode])
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
