"""Part C2 (Wave 6 W6-C): 0-CU Stage-1 Condition B audit of pure-`formula_llr` Top-3 formula pass.

Audits the `2 -> 9` Condition B `wrong_formula` jump on `enveda_0_4`, `timsbench`,
`public_natural_products`, and `gnps_timstof_stress` (dev04 folds 0-4, zero CASMI files):
  1. Decomposes `formula_rank` (legacy, from `evaluation_runs` / `dev04_cube`) vs
     pure `formula_llr_fix3` (shipped in `wave_d_s4_t1a_v2_t1c_reach_v3` via `window5_prior_ppm`)
     at Top-2 and Top-3.
  2. Runs the exact live parent-grounded Reach v2/v3 generators (`vnp1`, `vnp2`, `glyco`, `mmp`,
     with `hide_noref` and answer excluded as parent + deleted from index) on the delta formulas:
       - `delta_fix3_top2`: formulas in `fix3_top2 \\ legacy_top2` (effect of fix3 at Top-2)
       - `delta_fix3_rank3`: the single 3rd formula `fix3_top3 \\ fix3_top2` (pure Top-3 addition)
       - `delta_legacy_rank3`: the single 3rd formula `legacy_top3 \\ legacy_top2`
  3. Counts disjoint Condition-B answers not already in the installed Reach v2/v3 `live` pool
     (`build/track2_reach_v2/score_cache/pools/{ds}_noref_live.parquet`) and net-new
     `(molecule_id, key)` Stage-2 pairs outside `build/track2_reach_v2/score_cache/{ds}_stage2_scores.parquet`.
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

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

RES_DIR = Path(__file__).resolve().parent
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MMP_LIB_PATH = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"
FOLDS = {"0", "1", "2", "3", "4"}
PROCESSES = 4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_generators_for_formulas(
    mols: list[str],
    target_formulas: dict[str, list[int]],
    flat_spec: Any,
    ref: Reference,
    pidx: VNG.RefParentIndex,
    idx: Index,
    mmp_lib: MEG.MMPLibrary,
    hidden: Any,
    del_map: dict[str, set[str]],
    ms2_ev: dict[str, Any],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Run all 4 parent-grounded Reach v2/v3 generators at exact live settings on `target_formulas`."""
    if not any(target_formulas.get(m) for m in mols):
        empty = {m: [] for m in mols}
        return {"vnp1": empty, "vnp2": empty, "glyco": empty, "mmp": empty}

    wide_cfg = DRW.WideStage1Config()
    # IMPORTANT: pass full `mols` so indices align with `flat_spec` and `hidden`!
    # 1. vnp1 (live wide_cfg: max_parents=16, min_modcos=0.55, cap=10)
    p1, _ = VNG.find_grounded_parents(
        mols, target_formulas, flat_spec, ref, pidx,
        hidden=hidden, excluded_parent_keys_by_mol=del_map,
        max_parents_per_mol=wide_cfg.max_vnp1_parents,
        min_modcos=wide_cfg.min_gen_vnp1_modcos,
        min_matched_peaks=2,
    )
    v1, _ = VNG.generate_grounded_virtual_candidates(
        p1, idx, deleted_keys_by_mol=del_map,
        max_virtual_per_mol=wide_cfg.vnp1_cap, processes=PROCESSES,
    )
    # 2. vnp2 (live wide_cfg: max_parents=8, min_modcos=0.58, cap=6)
    p2, _ = DRW.find_grounded_2step_parents(
        mols, target_formulas, flat_spec, ref, pidx,
        hidden=hidden, excluded_parent_keys_by_mol=del_map,
        max_parents_per_mol=wide_cfg.max_vnp2_parents,
        min_modcos=wide_cfg.min_gen_vnp2_modcos,
        min_matched_peaks=2,
    )
    v2, _ = DRW.generate_raw_2step_candidates(
        p2, idx, deleted_keys_by_mol=del_map,
        max_virtual_per_mol=wide_cfg.vnp2_cap, processes=PROCESSES,
    )
    # 3. glyco parent (live settings: max_parents=8, min_modcos=0.55, max_virtual=4)
    gp, _ = GR.find_grounded_conjugate_parents(
        mols, target_formulas, flat_spec, ref, pidx,
        hidden=hidden, excluded_parent_keys_by_mol=del_map,
        max_parents_per_mol=8, min_modcos=0.55,
    )
    vg, _ = GR.generate_conjugate_recomb_candidates(
        gp, idx, ms2_evidence_by_mol=ms2_ev,
        deleted_keys_by_mol=del_map, max_virtual_per_mol=4, processes=PROCESSES,
    )
    # 4. mmp parent (live settings: max_parents=12, min_modcos=0.50, max_cands=4, max_prod=8)
    mp, _ = MEG.find_mmp_grounded_parents(
        mols, target_formulas, flat_spec, ref, pidx, mmp_lib,
        hidden=hidden, excluded_parent_keys_by_mol=del_map,
        max_parents_per_mol=12, min_modcos=0.50,
    )
    vm, _ = MEG.generate_mmp_parent_edits(
        mp, idx, mmp_lib, deleted_keys_by_mol=del_map,
        max_candidates_per_mol=4, max_products_per_parent=8,
    )
    return {"vnp1": v1, "vnp2": v2, "glyco": vg, "mmp": vm}


def main() -> int:
    t0 = time.time()
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    mmp_lib = MEG.MMPLibrary.from_json(MMP_LIB_PATH)
    _log(f"Loaded Reference ({ref.n:,}), Index, RefParentIndex ({pidx.n_parents:,}), MMPLibrary")

    report: dict[str, Any] = {"script": "pipeline/results/track2_weak_stage1_formula3/run_part_c2_audit.py", "datasets": {}}

    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        mols_f = molecules[(molecules["dataset"] == ds) & (molecules["fold"].isin(FOLDS))]
        mols = sorted(mols_f["molecule_id"].astype(str).tolist())
        mset = set(mols)
        b_ds = base[(base["dataset"] == ds) & (base["molecule_id"].isin(mset))]

        tfk = {str(m): set(int(x) & 0xFFFFFFFFFFFFFFFF for x in g["formula_key"].unique()) for m, g in b_ds[b_ds["is_answer"]].groupby("molecule_id")}
        tkeys = {m: set(truth.get(m, set())) for m in mols}

        # Existing Reach v2/v3 live pool (Cond B, noref) & scored Stage-2 pairs
        lp = pq.read_table(CACHE_DIR / "pools" / f"{ds}_noref_live.parquet").to_pandas()
        lpB = lp[lp["condition"] == "B"]
        live_keys = {str(m): set(g["key"].astype(str)) for m, g in lpB.groupby("molecule_id")}
        sc_df = pq.read_table(CACHE_DIR / f"{ds}_stage2_scores.parquet", columns=["molecule_id", "key"]).to_pandas()
        scored_pairs = set(zip(sc_df["molecule_id"].astype(str), sc_df["key"].astype(str)))

        # Build Condition-B formula lists per molecule (excluding answer rows)
        leg_top2: dict[str, list[int]] = {}
        leg_top3: dict[str, list[int]] = {}
        fix3_top2: dict[str, list[int]] = {}
        fix3_top3: dict[str, list[int]] = {}
        for m, g in b_ds.groupby("molecule_id", sort=False):
            ms = str(m)
            gB = g[~g["is_answer"]]
            if gB.empty:
                leg_top2[ms] = leg_top3[ms] = fix3_top2[ms] = fix3_top3[ms] = []
                continue
            fa = gB.groupby("formula_key", as_index=False).agg(
                fr=("formula_rank", "min"),
                fix3=("formula_llr_fix3", "max"),
            )
            by_fr = [int(x) & 0xFFFFFFFFFFFFFFFF for x in fa.sort_values(["fr", "formula_key"])["formula_key"]]
            by_f3 = [int(x) & 0xFFFFFFFFFFFFFFFF for x in fa.sort_values(["fix3", "formula_key"], ascending=[False, True])["formula_key"]]
            leg_top2[ms] = by_fr[:2]
            leg_top3[ms] = by_fr[:3]
            fix3_top2[ms] = by_f3[:2]
            fix3_top3[ms] = by_f3[:3]

        # Delta formula sets
        deltas = {
            "delta_fix3_top2_vs_leg2": {m: [fk for fk in fix3_top2.get(m, []) if fk not in set(leg_top2.get(m, []))] for m in mols},
            "delta_fix3_rank3_vs_fix3_2": {m: [fk for fk in fix3_top3.get(m, []) if fk not in set(fix3_top2.get(m, []))] for m in mols},
            "delta_leg_rank3_vs_leg2": {m: [fk for fk in leg_top3.get(m, []) if fk not in set(leg_top2.get(m, []))] for m in mols},
        }

        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, mols, ref)
        ms2_ev = GR.detect_ms2_conjugate_evidence(mols, flat_spec)

        ds_res: dict[str, Any] = {
            "n_molecules": len(mols),
            "n_with_true_formula_in_base": len(tfk),
            "live_pool_condB_hits": sum(1 for m in mols if tkeys[m] & live_keys.get(m, set())),
            "formula_recall": {
                "legacy_top2": sum(1 for m in mols if tfk.get(m, set()) & set(leg_top2.get(m, []))),
                "legacy_top3": sum(1 for m in mols if tfk.get(m, set()) & set(leg_top3.get(m, []))),
                "fix3_top2": sum(1 for m in mols if tfk.get(m, set()) & set(fix3_top2.get(m, []))),
                "fix3_top3": sum(1 for m in mols if tfk.get(m, set()) & set(fix3_top3.get(m, []))),
            },
            "deltas": {},
        }

        for dname, dform in deltas.items():
            t1 = time.time()
            n_mols_with_delta = sum(1 for m in mols if dform.get(m))
            gens = run_generators_for_formulas(
                mols, dform, flat_spec, ref, pidx, idx, mmp_lib, hidden, tkeys, ms2_ev
            )
            all_keys_by_mol: dict[str, set[str]] = {}
            by_src_hits = {s: 0 for s in gens}
            by_src_disjoint = {s: 0 for s in gens}
            new_pairs_total: set[tuple[str, str]] = set()
            all_pairs_total: set[tuple[str, str]] = set()
            for s, gmap in gens.items():
                for m, clist in gmap.items():
                    ks = {str(r["key"]) for r in clist}
                    all_keys_by_mol.setdefault(m, set()).update(ks)
                    for k in ks:
                        all_pairs_total.add((m, k))
                        if (m, k) not in scored_pairs:
                            new_pairs_total.add((m, k))
                    if ks & tkeys.get(m, set()):
                        by_src_hits[s] += 1
                        if not (tkeys.get(m, set()) & live_keys.get(m, set())):
                            by_src_disjoint[s] += 1

            disjoint_mids = sorted(
                m for m, ks in all_keys_by_mol.items()
                if (ks & tkeys.get(m, set())) and not (tkeys.get(m, set()) & live_keys.get(m, set()))
            )
            total_hits = sum(1 for m, ks in all_keys_by_mol.items() if ks & tkeys.get(m, set()))
            ds_res["deltas"][dname] = {
                "n_mols_with_delta_formula": n_mols_with_delta,
                "total_generated_pairs_condB_noref": len(all_pairs_total),
                "net_new_pairs_outside_score_cache": len(new_pairs_total),
                "condB_hits_any": total_hits,
                "condB_disjoint_vs_live_pool": len(disjoint_mids),
                "disjoint_molecule_ids": disjoint_mids[:30],
                "by_source_hits": by_src_hits,
                "by_source_disjoint": by_src_disjoint,
                "seconds": round(time.time() - t1, 1),
            }
            _log(
                f"[{ds}] {dname}: mols={n_mols_with_delta}, pairs={len(all_pairs_total):,} "
                f"(net_new={len(new_pairs_total):,}), hits={total_hits}, "
                f"disjoint_vs_live={len(disjoint_mids)} ({by_src_disjoint}) in {time.time()-t1:.1f}s"
            )

        report["datasets"][ds] = ds_res

    # Aggregate NP04 and dev04 totals
    np_ds = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
    agg: dict[str, Any] = {}
    for dname in ("delta_fix3_top2_vs_leg2", "delta_fix3_rank3_vs_fix3_2", "delta_leg_rank3_vs_leg2"):
        agg[dname] = {
            "np04_disjoint_vs_live": sum(report["datasets"][ds]["deltas"][dname]["condB_disjoint_vs_live_pool"] for ds in np_ds),
            "dev04_disjoint_vs_live": sum(report["datasets"][ds]["deltas"][dname]["condB_disjoint_vs_live_pool"] for ds in DC.DEV_DATASETS),
            "np04_net_new_pairs_condB_noref": sum(report["datasets"][ds]["deltas"][dname]["net_new_pairs_outside_score_cache"] for ds in np_ds),
            "dev04_net_new_pairs_condB_noref": sum(report["datasets"][ds]["deltas"][dname]["net_new_pairs_outside_score_cache"] for ds in DC.DEV_DATASETS),
        }
    report["aggregate"] = agg
    report["seconds"] = round(time.time() - t0, 1)
    out_p = RES_DIR / "part_c2_formula3_audit.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Aggregate: {json.dumps(agg, indent=2)}")
    _log(f"Wrote {out_p} in {report['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
