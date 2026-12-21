"""Idea #49a kill-test: `e180_only_keys.npy` synthetic contamination in `AnalogueIndex` (`an = 1.8607`).

1. Measures how heavily `e180_only_keys.npy` (180,650 keys; 808,154 / 1,906,393 = 42.39% usable
   reference spectra) populates top-100, top-5, and top-1 shifted analogues across `dev04`
   (`enveda_0_4`, `timsbench`, `public_np_0_4`, `gnps_0_4`).
2. Evaluates on top of `wave_d_s4_t1a_v2_t1c` (dev04, noref/twins/nolib):
   - `e180_exclude`: full exclusion of `e180_only_keys.npy` from `AnalogueIndex`
   - `e180_hg090`: `>= 0.90` high-gate for `e180` analogues (filtering `e180` spectra with `sim < 0.90`
     before top-100 selection)
   - `rand_ctrl_s0`, `rand_ctrl_s1`: mandatory matched random-key-mask controls of equal usable
     spectrum share (42.39% of usable spectra, sampled over reference keys with seeds 20261203, 20261204)
3. Caches per-dataset found analogues (`baseline`, `e180_exclude`, `e180_hg090`) into worktree
   `build/w9d/exp49a_analogues.pkl` for reuse by Idea #49b (tautomer canonicalization).
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import judge
from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank import analogue_term as AT
from pipeline.isomer_rank import score
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.results.track1_w9d_analogue_prior.common import (
    AN_WEIGHT,
    Dev04T1Av2T1CHarness,
    format_diff,
    summarize_against_base,
)

OUT_DIR = Path(__file__).resolve().parent
BUILD_W9D = OUT / "w9d"
ANALOGUE_FORM = {"substructure": 5, "pool": "top3", "modes": "pooled"}
PROCS = 4


def sample_matched_random_spec_mask(
    ref: Reference,
    usable_mask: np.ndarray,
    target_usable_specs: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample a random subset of reference keys whose usable spectrum count matches `target_usable_specs`."""
    spec_key = np.asarray(ref.spectrum_key, np.int64)
    n_keys = len(ref.keys)
    usable_per_key = np.bincount(spec_key[usable_mask], minlength=n_keys)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_keys)
    csum = np.cumsum(usable_per_key[perm])
    cut = int(np.searchsorted(csum, target_usable_specs, side="left"))
    chosen_keys = perm[: cut + 1]
    key_mask = np.zeros(n_keys, dtype=bool)
    key_mask[chosen_keys] = True
    spec_mask = key_mask[spec_key]
    actual_usable = int((usable_mask & spec_mask).sum())
    info = {
        "seed": seed,
        "n_keys": int(len(chosen_keys)),
        "target_usable_specs": int(target_usable_specs),
        "actual_usable_specs": actual_usable,
        "share_usable": round(actual_usable / max(int(usable_mask.sum()), 1), 6),
    }
    return spec_mask, info


def find_with_global_mask(
    index: A.AnalogueIndex,
    spectra: dict[str, list[tuple]],
    hidden: dict[str, np.ndarray],
    global_exclude_specs: np.ndarray | None,
    *,
    e180_spec_mask: np.ndarray | None = None,
    e180_min_sim: float | None = None,
    processes: int = PROCS,
) -> dict[str, A.Analogues]:
    """Run `AnalogueIndex` search with an optional global spectrum exclusion mask OR an `e180` high-gate."""
    # Precompute base visibility arrays per polarity
    base_vis: dict[int, np.ndarray] = {}
    for s, p in index.pol.items():
        m = np.ones(len(p.rows), dtype=np.bool_)
        if global_exclude_specs is not None:
            m[global_exclude_specs[p.rows]] = False
        base_vis[s] = m

    def one(mid: str) -> A.Analogues:
        h = hidden.get(mid)
        if h is None or len(h) == 0:
            vis = base_vis
        else:
            vis = {}
            for s, p in index.pol.items():
                m = base_vis[s].copy()
                hs = h[index.sign_of[h] == s]
                if len(hs):
                    m[index.where[hs]] = False
                vis[s] = m
        results = [index.search(sp, vis) for sp in spectra[mid]]
        if e180_spec_mask is not None and e180_min_sim is not None and results:
            filtered = []
            for rows, cos, ent, m, dm in results:
                if len(rows) == 0:
                    filtered.append((rows, cos, ent, m, dm))
                    continue
                sim = cos if A.SIM == "cos" else ent
                keep = (~e180_spec_mask[rows]) | (sim >= float(e180_min_sim))
                filtered.append((rows[keep], cos[keep], ent[keep], m[keep], dm[keep]))
            results = filtered
        return index.analogues(results)

    ids = list(spectra)
    if processes > 1 and len(ids) > 1:
        with ThreadPoolExecutor(processes) as ex:
            res = list(ex.map(one, ids))
    else:
        res = [one(mid) for mid in ids]
    return dict(zip(ids, res))


def compute_ana_from_found(
    sub_df,
    mols: list[str],
    mol_arr: np.ndarray,
    found: dict[str, A.Analogues],
    structures: A.Structures,
    fp_cache: dict[str, np.ndarray | None],
) -> np.ndarray:
    """Compute exact `raw_ana` for shortlisted rows given precomputed `found` analogues."""
    short = np.flatnonzero(sub_df["in_shortlist"].to_numpy(dtype=bool))
    centre = np.ones(len(short), dtype=np.float64)
    formula_key = sub_df["formula_key"].to_numpy()
    keys = sub_df["key"].astype(str).to_numpy()
    smiles = sub_df["smiles"].astype(str).to_numpy()
    m_of = mol_arr[short]
    out = np.zeros(len(mol_arr), dtype=np.float64)
    bounds = np.flatnonzero(np.r_[True, m_of[1:] != m_of[:-1], True]) if len(short) else np.zeros(1, np.int64)
    form = AT.check_form(ANALOGUE_FORM)
    for i in range(len(bounds) - 1):
        r = short[bounds[i] : bounds[i + 1]]
        mid = mols[int(mol_arr[r[0]])]
        an = found.get(mid, A.Analogues.empty())
        afp = structures.of(an.key)[0] if len(an) else np.zeros((0, A.N_FP_BYTES), np.uint8)
        sl_smiles = [smiles[j] for j in r]
        sl_fps = [fp_cache[s] for s in sl_smiles]
        ana_smiles = structures.smiles_of(an.key[: form["substructure"]]) if len(an) else []
        out[r] = AT.molecule_terms(
            centre[bounds[i] : bounds[i + 1]],
            formula_key[r],
            keys[r],
            sl_fps,
            an,
            afp,
            AT.EPS,
            form=form,
            smiles=sl_smiles,
            analogue_smiles=ana_smiles,
        )
    return out


def contamination_stats(
    found: dict[str, A.Analogues],
    e180_key_set: set[str],
    mols_keep: set[str],
) -> dict[str, Any]:
    """Measure e180 share in top-100, top-5, and top-1 shifted (|shift| > ZERO_DA) and all analogues."""
    n_mol = 0
    n_with = 0
    top100_all_tot = top100_all_e180 = 0
    top100_sh_tot = top100_sh_e180 = 0
    top5_sh_tot = top5_sh_e180 = 0
    top1_sh_tot = top1_sh_e180 = 0
    mol_any_e180_top5 = 0
    for mid in mols_keep:
        an = found.get(mid)
        if an is None:
            continue
        n_mol += 1
        if len(an) == 0:
            continue
        n_with += 1
        is_e = np.array([str(k) in e180_key_set for k in an.key], dtype=bool)
        is_sh = ~np.asarray(an.zero, dtype=bool)
        top100_all_tot += len(an)
        top100_all_e180 += int(is_e.sum())
        sh_idx = np.flatnonzero(is_sh)
        top100_sh_tot += len(sh_idx)
        top100_sh_e180 += int(is_e[sh_idx].sum())
        sh5 = sh_idx[:5]
        top5_sh_tot += len(sh5)
        top5_sh_e180 += int(is_e[sh5].sum())
        if len(sh5) and is_e[sh5].any():
            mol_any_e180_top5 += 1
        if len(sh_idx):
            top1_sh_tot += 1
            top1_sh_e180 += int(is_e[sh_idx[0]])
    return {
        "n_mol": n_mol,
        "n_with_analogues": n_with,
        "top100_all_e180_share": round(top100_all_e180 / max(top100_all_tot, 1), 4),
        "top100_shifted_e180_share": round(top100_sh_e180 / max(top100_sh_tot, 1), 4),
        "top5_shifted_e180_share": round(top5_sh_e180 / max(top5_sh_tot, 1), 4),
        "top1_shifted_e180_share": round(top1_sh_e180 / max(top1_sh_tot, 1), 4),
        "mols_with_e180_in_top5_shifted_share": round(mol_any_e180_top5 / max(n_with, 1), 4),
    }


def main() -> None:
    t0 = time.time()
    print("Loading Reference, AnalogueIndex, Structures, and Dev04T1Av2T1CHarness...", flush=True)
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    harness = Dev04T1Av2T1CHarness(ref=ref)
    index = A.AnalogueIndex(ref, log=lambda s: print(f"  {s}", flush=True))
    structures = A.Structures(INPUTS / "isomer_rank" / "analogue" / "structures.parquet")

    e180_arr = score.load_excluded_keys(INPUTS / "isomer_rank" / "e180_only_keys.npy")
    e180_key_set = {k.decode("ascii") for k in e180_arr}
    ref_keys_s14 = np.asarray(ref.keys, dtype="S14")
    is_e180_key = score.mask_excluded_keys(ref_keys_s14, e180_arr)
    is_e180_spec = is_e180_key[np.asarray(ref.spectrum_key, np.int64)]

    ok_add, _, _ = A.monomer_adducts(ref.adducts)
    has_peaks = np.diff(np.asarray(ref.spectrum_peak_starts)) > 0
    usable_mask = ok_add[np.asarray(ref.spectrum_adduct, np.int64)] & has_peaks
    n_e180_usable = int((usable_mask & is_e180_spec).sum())

    rand0_spec, rand0_info = sample_matched_random_spec_mask(ref, usable_mask, n_e180_usable, seed=20261203)
    rand1_spec, rand1_info = sample_matched_random_spec_mask(ref, usable_mask, n_e180_usable, seed=20261204)
    print(f"e180 usable specs: {n_e180_usable:,} / {int(usable_mask.sum()):,} ({100*n_e180_usable/int(usable_mask.sum()):.2f}%)", flush=True)
    print(f"rand0: {rand0_info}", flush=True)
    print(f"rand1: {rand1_info}", flush=True)

    # Precompute Morgan FPs for all unique shortlisted SMILES once
    t_fp = time.time()
    sl_smiles_all = harness.base.loc[harness.base["in_shortlist"], "smiles"].astype(str).unique().tolist()
    fp_cache = {s: A.fingerprint(s) for s in sl_smiles_all}
    print(f"Fingerprinted {len(fp_cache):,} unique shortlist SMILES in {time.time() - t_fp:.1f}s", flush=True)

    variants = [
        ("baseline", None, None, None),
        ("e180_exclude", is_e180_spec, None, None),
        ("e180_hg090", None, is_e180_spec, 0.90),
        ("rand_ctrl_s0", rand0_spec, None, None),
        ("rand_ctrl_s1", rand1_spec, None, None),
    ]

    found_by_var: dict[str, dict[str, dict[str, A.Analogues]]] = {v[0]: {} for v in variants}
    ana_by_var: dict[str, dict[str, np.ndarray]] = {v[0]: {} for v in variants}
    base_parity: dict[str, float] = {}

    for ds in judge.DC.DEV_DATASETS:
        d = harness.cache[(ds, "noref")]
        mols = d["mols"]
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        sp_df = pq.read_table(
            run_dir / "spectra" / "spectra.parquet",
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"],
        ).to_pandas()
        sp_map = A.molecule_spectra(sp_df)
        sp_ds = {m: sp_map.get(m, []) for m in mols}
        hidden, _ = A.read_hide(run_dir / "hide_noref.parquet", ref, mols)

        for vname, excl_mask, hg_mask, hg_cut in variants:
            tv = time.time()
            found = find_with_global_mask(
                index, sp_ds, hidden, excl_mask,
                e180_spec_mask=hg_mask, e180_min_sim=hg_cut, processes=PROCS,
            )
            ana_new = compute_ana_from_found(d["sub"], mols, d["mol_arr"], found, structures, fp_cache)
            if vname in ("baseline", "e180_exclude", "e180_hg090"):
                found_by_var[vname][ds] = found
            ana_by_var[vname][ds] = ana_new
            if vname == "baseline":
                raw_ana = np.nan_to_num(d["sub"]["raw_ana"].to_numpy(np.float64), nan=0.0)
                short = np.flatnonzero(d["sub"]["in_shortlist"].to_numpy(dtype=bool))
                max_d = float(np.abs(ana_new[short] - raw_ana[short]).max())
                base_parity[ds] = max_d
            print(f"  [{ds}] {vname:14s}: {time.time() - tv:.1f}s", flush=True)

    print("Baseline raw_ana parity max_abs_diff:", base_parity, flush=True)

    # Save cached found analogues for 49b
    BUILD_W9D.mkdir(parents=True, exist_ok=True)
    cache_path = BUILD_W9D / "exp49a_analogues.pkl"
    with cache_path.open("wb") as fh:
        pickle.dump(found_by_var, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved cached analogues to {cache_path}", flush=True)

    # Contamination diagnostic on dev04 folds
    contam: dict[str, Any] = {}
    for slice_name, ds_name in [
        ("enveda_0_4", "enveda_natural_products"),
        ("timsbench", "timsbench_plant_standards"),
        ("public_np_0_4", "public_natural_products"),
        ("gnps_0_4", "gnps_timstof_stress"),
    ]:
        keep_mids = set(harness.mols_df.loc[harness.masks[slice_name], "molecule_id"].astype(str).tolist())
        contam[slice_name] = contamination_stats(found_by_var["baseline"][ds_name], e180_key_set, keep_mids)
    print("\n=== e180 Contamination in Baseline AnalogueIndex (dev04) ===", flush=True)
    for k, v in contam.items():
        print(f"  {k:15s}: {v}", flush=True)

    # Evaluate each variant incrementally on top of wave_d_s4_t1a_v2_t1c
    results: dict[str, Any] = {
        "e180_reference_stats": {
            "ref_keys": int(len(ref.keys)),
            "e180_keys": int(is_e180_key.sum()),
            "usable_spectra": int(usable_mask.sum()),
            "e180_usable_spectra": n_e180_usable,
            "e180_usable_share": round(n_e180_usable / int(usable_mask.sum()), 6),
        },
        "random_controls": {"rand_ctrl_s0": rand0_info, "rand_ctrl_s1": rand1_info},
        "baseline_raw_ana_parity_max_abs_diff": base_parity,
        "contamination": contam,
        "variants_vs_t1a_v2_t1c": {},
    }

    print("\n=== Idea #49a Paired Diffs vs wave_d_s4_t1a_v2_t1c ===", flush=True)
    for vname, _, _, _ in variants[1:]:
        tot_delta = {}
        for ds in judge.DC.DEV_DATASETS:
            d = harness.cache[(ds, "noref")]
            raw_ana_base = np.nan_to_num(d["sub"]["raw_ana"].to_numpy(np.float64), nan=0.0)
            tot_delta[ds] = AN_WEIGHT * (ana_by_var[vname][ds] - raw_ana_base)
        rr_new, _ = harness.evaluate(tot_delta_by_ds=tot_delta, modes=("noref", "twins", "nolib"), recompute_t1c=True)
        rep = summarize_against_base(rr_new, harness.base_rr, harness.masks, harness.has_ref_mask)
        results["variants_vs_t1a_v2_t1c"][vname] = rep
        print(f"\n--- {vname} ---", flush=True)
        for mode in ("nolib", "noref", "twins"):
            r = rep[mode]
            print(
                f"  {mode:5s} | np={format_diff(r['np_0_4'])} | env={format_diff(r['enveda_0_4'])} | "
                f"dev={format_diff(r['dev_0_4'])} | pub={format_diff(r['dev_pubchem_only'])}",
                flush=True,
            )

    out_json = OUT_DIR / "exp49a_e180_mask.json"
    results["elapsed_s"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_json} in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
