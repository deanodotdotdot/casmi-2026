"""Step 4: Fast 0-CU dev04 evaluation + RefParentIndex Stage-1 LAO yield for W9-G Idea #54 (MetaSci).

1. Direct paired evaluation of `wave_d_s4_t1a_v2_t1c + MetaSci` vs `wave_d_s4_t1a_v2_t1c` across dev04
   (`noref`, `twins`, `has_ref_twins`) with 10,000-rep paired bootstrap 95% CIs.
2. `RefParentIndex` parent yield on dev04 LAO (`Condition B`, masking `deleted_keys` from MetaSci too,
   excluding `e180` keys per `#51a`).
3. Zero CASMI reads; zero GPU compute.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.formula_to_isomer import virtual_np_grounded as VNG  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank import virtual_np_stage as VNS  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1_w9d_analogue_prior.common import (  # noqa: E402
    Dev04T1Av2T1CHarness,
    format_diff,
    summarize_against_base,
)

WORK = OUT / "metasci_msv000101494"
REF_AUG_DIR = WORK / "reference_plus_metasci"
HIDE_AUG_DIR = WORK / "hide"
RESULTS_DIR = Path(__file__).resolve().parent
OUT_JSON = RESULTS_DIR / "dev04_metasci_eval.json"


def eval_dev04_library(harness: Dev04T1Av2T1CHarness, aug_ref: Reference) -> dict[str, Any]:
    cfg = harness.cfg
    lib_by_ds_mode: dict[tuple[str, str], np.ndarray] = {}
    cut_by_ds_mode: dict[tuple[str, str], np.ndarray] = {}
    aug_has_ref_mids: set[str] = set()
    promo_stats: dict[str, Any] = {}

    for ds in DC.DEV_DATASETS:
        assert "casmi" not in ds.lower()
        promo_stats[ds] = {}
        for mode in ("noref", "twins"):
            d = harness.cache[(ds, mode)]
            mols = d["mols"]
            mol_arr = d["mol_arr"]
            sub = d["sub"]
            keys = sub["key"].astype(str).tolist()
            e180_mask = d["e180_mask"]
            key_index = aug_ref.key_index(keys)
            sp = d["sp"]
            hide_path = HIDE_AUG_DIR / ds / f"hide_{mode}.parquet"
            hidden, _ = LM.read_hide(hide_path, mols, aug_ref)
            min_m = int(cfg.library_min_matched)
            e180_mm = int(cfg.e180_high_gate_min_matched)
            per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
            lib, _, _, _ = LM.library_matches(
                aug_ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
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
            lib_by_ds_mode[(ds, mode)] = lib
            cut_by_ds_mode[(ds, mode)] = eff_cut

            if mode == "twins":
                lib_mm1, _, _, _ = LM.library_matches(
                    aug_ref, mol_arr, key_index, sp, hidden, log=lambda *a: None,
                    metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                    min_matched_peaks=1, polarity_blend=1.0,
                )
                for ci in np.flatnonzero(d["is_ans"] & np.isfinite(lib_mm1)):
                    aug_has_ref_mids.add(mols[mol_arr[ci]])

            # Promotion diff diagnostics
            lib0 = d["lib"]
            p0 = np.nan_to_num(lib0, nan=-np.inf) >= d["eff_cut"]
            p1 = np.nan_to_num(lib, nan=-np.inf) >= eff_cut
            is_ans = d["is_ans"]
            new_p = p1 & ~p0
            promo_stats[ds][mode] = {
                "promoted_base": int(p0.sum()),
                "promoted_aug": int(p1.sum()),
                "new_promotions": int(new_p.sum()),
                "new_promotions_answers": int((new_p & is_ans).sum()),
                "new_promotions_wrong": int((new_p & ~is_ans).sum()),
                "lost_promotions": int((p0 & ~p1).sum()),
            }

    rr_new, pl_new = harness.evaluate(
        lib_by_ds_mode=lib_by_ds_mode,
        cut_by_ds_mode=cut_by_ds_mode,
        modes=("noref", "twins"),
        recompute_t1c=True,
    )

    aug_has_ref_mask = np.array([m in aug_has_ref_mids for m in harness.mids_all], dtype=bool)
    newly_covered_twins = aug_has_ref_mask & ~harness.has_ref_mask
    summary = summarize_against_base(
        rr_new,
        harness.base_rr,
        harness.masks,
        harness.has_ref_mask,
        modes=("noref", "twins"),
        extra_masks={
            "np_0_4_has_ref_aug": harness.masks["np_0_4"] & aug_has_ref_mask,
            "dev_0_4_has_ref_aug": harness.masks["dev_0_4"] & aug_has_ref_mask,
        },
    )

    # Record every molecule that moved in dev_0_4
    moved: dict[str, list[dict[str, Any]]] = {}
    dev_mask = harness.masks["dev_0_4"]
    ds_of = harness.mols_df["dataset"].astype(str).to_numpy()
    for mode in ("noref", "twins"):
        diff = rr_new[mode] - harness.base_rr[mode]
        idx = np.flatnonzero(dev_mask & (np.abs(diff) > 1e-12))
        rows = []
        for i in idx:
            rows.append({
                "molecule_id": harness.mids_all[i],
                "dataset": ds_of[i],
                "fold": str(harness.folds[i]),
                "place_base": int(harness.base_pl[mode][i]) if harness.base_pl[mode][i] < 999999 else None,
                "place_aug": int(pl_new[mode][i]) if pl_new[mode][i] < 999999 else None,
                "rr_base": round(float(harness.base_rr[mode][i]), 4),
                "rr_aug": round(float(rr_new[mode][i]), 4),
                "rr_diff": round(float(diff[i]), 4),
                "had_ref_base": bool(harness.has_ref_mask[i]),
                "has_ref_aug": bool(aug_has_ref_mask[i]),
            })
        rows.sort(key=lambda r: -abs(r["rr_diff"]))
        moved[mode] = rows

    print("\n=== Direct Paired vs wave_d_s4_t1a_v2_t1c (10,000-rep bootstrap) ===")
    for mode in ("noref", "twins"):
        print(f"--- {mode} ---")
        for sl in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "np_cho", "dev_pubchem_only", "dev_0_4"):
            d = summary[mode][sl]
            print(f"  {sl:22s} n={d['n']:4d} base={d['base']:.4f} new={d['new']:.4f} {format_diff(d)}")
        if mode == "twins":
            for sl in ("np_0_4_has_ref", "dev_0_4_has_ref", "np_0_4_has_ref_aug", "dev_0_4_has_ref_aug"):
                d = summary[mode][sl]
                print(f"  {sl:22s} n={d['n']:4d} base={d['base']:.4f} new={d['new']:.4f} {format_diff(d)}")

    return {
        "summary_vs_t1a_v2_t1c": summary,
        "has_ref_twins_counts": {
            "base_dev_0_4": int((harness.masks["dev_0_4"] & harness.has_ref_mask).sum()),
            "aug_dev_0_4": int((harness.masks["dev_0_4"] & aug_has_ref_mask).sum()),
            "newly_covered_dev_0_4": int((harness.masks["dev_0_4"] & newly_covered_twins).sum()),
            "base_np_0_4": int((harness.masks["np_0_4"] & harness.has_ref_mask).sum()),
            "aug_np_0_4": int((harness.masks["np_0_4"] & aug_has_ref_mask).sum()),
            "newly_covered_np_0_4": int((harness.masks["np_0_4"] & newly_covered_twins).sum()),
        },
        "promotion_stats": promo_stats,
        "moved": moved,
    }


def eval_ref_parent_index_lao(base_ref: Reference, aug_ref: Reference) -> dict[str, Any]:
    """Check RefParentIndex Stage-1 parent & raw hit yield on dev04 LAO (Condition B, e180 excluded per #51a)."""
    t0 = time.time()
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    e180_path = INPUTS / "isomer_rank" / "e180_only_keys.npy"
    e180_keys = frozenset(np.load(e180_path, allow_pickle=True).astype(str).tolist())

    pidx_base = VNG.RefParentIndex(idx, base_ref, np_only=False, exclude_keys=e180_keys)
    # Augmented RefParentIndex: same in_library parents PLUS any index.arrow molecule that now has a spectrum in aug_ref
    pidx_aug_inlib = VNG.RefParentIndex(idx, aug_ref, np_only=False, exclude_keys=e180_keys)

    # Check how many net-new MetaSci IK14s exist in index.arrow (even if in_library=False)
    meta_keys = set(
        pq.read_table(WORK / "metasci_clean.parquet", columns=["molecule_key"]).column("molecule_key").to_pylist()
    )
    base_ref_keys = set(base_ref.keys.astype(str).tolist())
    net_new_meta = meta_keys - base_ref_keys - set(e180_keys)

    # Evaluate Stage-1 find_grounded_parents + generate_grounded_virtual_candidates on dev04 LAO (Condition B)
    mols_df = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet").to_pandas()
    dev04_mols = set(mols_df.loc[mols_df["is_dev04"].astype(bool), "molecule_id"].astype(str).tolist())
    base_cands = pq.read_table(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "formula_key", "formula_rank", "is_answer"],
    ).to_pandas()

    per_ds: dict[str, Any] = {}
    tot_base_hits = 0
    tot_aug_hits = 0
    tot_base_parents = 0
    tot_aug_parents = 0
    tot_mols = 0

    for ds in ("public_natural_products", "enveda_natural_products", "timsbench_plant_standards"):
        sub = base_cands[(base_cands["dataset"] == ds) & (base_cands["molecule_id"].isin(dev04_mols))]
        mids = sorted(sub["molecule_id"].astype(str).unique().tolist())
        # Build top-5 formula keys & Condition B deleted_keys (answer keys)
        top_f: dict[str, list[int]] = {}
        del_map: dict[str, set[str]] = {}
        for mid, grp in sub.groupby("molecule_id", sort=False):
            m = str(mid)
            fkeys = [int(x) & 0xFFFFFFFFFFFFFFFF for x in grp.sort_values("formula_rank")["formula_key"].drop_duplicates().head(5).tolist()]
            top_f[m] = fkeys
            ans_k = set(grp.loc[grp["is_answer"].astype(bool), "key"].astype(str).tolist())
            del_map[m] = ans_k

        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        fs = VNS.load_flat_spectra(spectra_path, mids)

        hd_base, _ = LM.read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet", mids, base_ref)
        hd_aug, _ = LM.read_hide(HIDE_AUG_DIR / ds / "hide_noref.parquet", mids, aug_ref)

        p_base, _ = VNG.find_grounded_parents(
            mids, top_f, fs, base_ref, pidx_base,
            hidden=hd_base, excluded_parent_keys_by_mol=del_map,
            max_parents_per_mol=12, min_modcos=0.45,
        )
        p_aug, _ = VNG.find_grounded_parents(
            mids, top_f, fs, aug_ref, pidx_aug_inlib,
            hidden=hd_aug, excluded_parent_keys_by_mol=del_map,
            max_parents_per_mol=12, min_modcos=0.45,
        )

        # Generate Stage-1 grounded virtual candidates (Condition B: deleted_keys_by_mol=del_map)
        v_base, _ = VNG.generate_grounded_virtual_candidates(
            p_base, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=24, processes=8,
        )
        v_aug, _ = VNG.generate_grounded_virtual_candidates(
            p_aug, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=24, processes=8,
        )

        hits_b = {m for m in mids if {r["key"] for r in v_base.get(m, ())} & del_map[m]}
        hits_a = {m for m in mids if {r["key"] for r in v_aug.get(m, ())} & del_map[m]}
        np_b = sum(len(p_base.get(m, ())) for m in mids)
        np_a = sum(len(p_aug.get(m, ())) for m in mids)

        per_ds[ds] = {
            "n_mols": len(mids),
            "parents_base": np_b,
            "parents_aug": np_a,
            "stage1_hits_base": len(hits_b),
            "stage1_hits_aug": len(hits_a),
            "stage1_hit_lift": len(hits_a) - len(hits_b),
            "gained_mols": sorted(hits_a - hits_b),
            "lost_mols": sorted(hits_b - hits_a),
        }
        tot_base_hits += len(hits_b)
        tot_aug_hits += len(hits_a)
        tot_base_parents += np_b
        tot_aug_parents += np_a
        tot_mols += len(mids)
        print(
            f"  [LAO Cond B {ds}] mols={len(mids)} parents={np_b}->{np_a} "
            f"hits={len(hits_b)}->{len(hits_a)} (lift={len(hits_a) - len(hits_b):+d})",
            flush=True,
        )

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "e180_excluded_count": len(e180_keys),
        "pidx_base_parents": pidx_base.n_parents,
        "pidx_aug_inlib_parents": pidx_aug_inlib.n_parents,
        "net_new_metasci_keys_not_in_base_ref": len(net_new_meta),
        "total_mols_np_dev04": tot_mols,
        "total_parents_base": tot_base_parents,
        "total_parents_aug": tot_aug_parents,
        "total_stage1_hits_base": tot_base_hits,
        "total_stage1_hits_aug": tot_aug_hits,
        "total_stage1_hit_lift": tot_aug_hits - tot_base_hits,
        "per_dataset": per_ds,
    }


def main() -> None:
    t0 = time.time()
    base_ref = Reference(INPUTS / "isomer_rank" / "reference")
    aug_ref = Reference(REF_AUG_DIR)
    harness = Dev04T1Av2T1CHarness(ref=base_ref)

    dev04_res = eval_dev04_library(harness, aug_ref)
    lao_res = eval_ref_parent_index_lao(base_ref, aug_ref)

    out = {
        "schema_version": "metasci_dev04_eval/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "dev04_library": dev04_res,
        "ref_parent_index_lao_cond_b": lao_res,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
