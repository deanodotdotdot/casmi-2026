"""Stage-1 Condition B reach & exact disjoint lift over `deep_reach` on `np_0_4` (zero CASMI)."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

NP_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--deep-reach-dir",
        type=Path,
        default=INPUTS / "track3_deep_reach",
        help="Path to deep_reach build directory containing score_cache/ (read-only).",
    )
    p.add_argument(
        "--deep-reach-repo",
        type=Path,
        default=ROOT,
        help="Checkout containing pipeline/formula_to_isomer/deep_reach_gen.py (read-only).",
    )
    args = p.parse_args()
    deep_reach_cache = args.deep_reach_dir.expanduser().resolve() / "score_cache"
    deep_reach_repo = args.deep_reach_repo.expanduser().resolve()

    t0 = time.time()
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(NP_DATASETS, base=base)

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    print(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,} in {pidx.seconds_to_build}s)", flush=True)

    # Load deep_reach_gen read-only via importlib to also measure disjoint lift vs full Stage-1 deep_reach
    import importlib.util
    _drg_path = deep_reach_repo / "pipeline/formula_to_isomer/deep_reach_gen.py"
    _spec = importlib.util.spec_from_file_location("deep_reach_gen_ro", _drg_path)
    assert _spec is not None and _spec.loader is not None
    DRG = importlib.util.module_from_spec(_spec)
    sys.modules["deep_reach_gen_ro"] = DRG
    _spec.loader.exec_module(DRG)

    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", NP_DATASETS, ("noref",))

    results: dict[str, dict] = {}
    cat_hits_disjoint_s1: Counter[str] = Counter()
    cat_hits_disjoint_s2: Counter[str] = Counter()
    rxn_hits_disjoint_s1: Counter[str] = Counter()

    tot = Counter()

    for ds in NP_DATASETS:
        ds_mols = sorted(molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str).tolist())
        ds_mols = [m for m in ds_mols if truth.get(m)]
        bdir = base_dirs[(ds, "noref")]
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {str(mid): grp.sort_values("rank", kind="mergesort") for mid, grp in rk_df.groupby("molecule_id", sort=False)}

        top_formulas: dict[str, list[int]] = {}
        seeds_B: dict[str, list[dict]] = {}
        del_map: dict[str, set[str]] = {}
        for mid in ds_mols:
            tkeys = set(truth.get(mid, set()))
            del_map[mid] = tkeys
            df_m = by_mid.get(mid)
            if df_m is None or df_m.empty:
                top_formulas[mid] = []
                seeds_B[mid] = []
                continue
            df_b = df_m[~df_m["key"].astype(str).isin(tkeys)]
            seen_f: list[int] = []
            for fk in df_b.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
                fki = int(fk)
                if fki not in seen_f:
                    seen_f.append(fki)
                    if len(seen_f) >= 2:
                        break
            top_formulas[mid] = seen_f
            seeds_B[mid] = [
                {
                    "smiles": str(row["smiles"]),
                    "formula_key": int(row["formula_key"]),
                    "rank": r_i,
                    "score": float(row["score"]),
                    "key": str(row["key"]),
                }
                for r_i, (_, row) in enumerate(df_b.head(5).iterrows(), start=1)
            ]

        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, ds_mols)
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, ds_mols, ref)

        # MS2 conjugate evidence
        ms2_ev = GR.detect_ms2_conjugate_evidence(ds_mols, flat_spec)

        # Glyco-Recomb Part A: Parent-grounded conjugate/acyl/disaccharide recombination
        gp, s_gp = GR.find_grounded_conjugate_parents(
            ds_mols, top_formulas, flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=del_map,
            max_parents_per_mol=10, min_modcos=0.45,
        )
        vp, s_vp = GR.generate_conjugate_recomb_candidates(
            gp, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol=del_map,
            max_virtual_per_mol=24, processes=5,
        )

        # Glyco-Recomb Part B: Top-5 known core sugar/acyl site migration
        vc, s_vc = GR.generate_core_recomb_candidates(
            seeds_B, idx, deleted_keys_by_mol=del_map,
            max_candidates_per_mol=32, processes=5,
        )

        # Load deep_reach Stage-2 cache (read-only)
        dr_s2_data = json.loads((deep_reach_cache / f"{ds}_noref_gen_v1.json").read_text(encoding="utf-8"))
        dr_s2_mB = dr_s2_data["mB"]

        # Check exact deep_reach Stage-1 coverage on all molecules where glyco_union hit AND dr_s2 missed
        # (plus use the official track3_deep_reach/stage1_reach_np04.json counts for dr_s1 baseline).
        glyco_hit_not_s2 = [
            mid for mid in ds_mols
            if (({r["key"] for r in vp.get(mid, ())} | {r["key"] for r in vc.get(mid, ())}) & del_map[mid])
            and not ({r["key"] for r in dr_s2_mB.get(mid, ())} & del_map[mid])
        ]
        k_dr_s1_extra: dict[str, set[str]] = {m: set() for m in glyco_hit_not_s2}
        if glyco_hit_not_s2:
            sub_spec = VNS.load_flat_spectra(spectra_path, glyco_hit_not_s2)
            sub_hid, _ = read_hide(hide_p, glyco_hit_not_s2, ref)
            sub_fk = {m: top_formulas[m] for m in glyco_hit_not_s2}
            sub_del = {m: del_map[m] for m in glyco_hit_not_s2}
            sub_seeds = {m: seeds_B[m] for m in glyco_hit_not_s2}
            p1, _ = VNG.find_grounded_parents(
                glyco_hit_not_s2, sub_fk, sub_spec, ref, pidx,
                hidden=sub_hid, excluded_parent_keys_by_mol=sub_del,
                max_parents_per_mol=12, min_modcos=0.45,
            )
            v1, _ = VNG.generate_grounded_virtual_candidates(
                p1, idx, deleted_keys_by_mol=sub_del, max_virtual_per_mol=24, processes=5,
            )
            p2, _ = DRG.find_grounded_2step_parents(
                glyco_hit_not_s2, sub_fk, sub_spec, ref, pidx,
                hidden=sub_hid, excluded_parent_keys_by_mol=sub_del,
                max_parents_per_mol=8, min_modcos=0.45,
            )
            v2, _ = DRG.generate_grounded_2step_candidates(
                p2, idx, deleted_keys_by_mol=sub_del, max_virtual_per_mol=24, processes=1,
            )
            vr, _ = DRG.generate_regio_swap_candidates(
                sub_seeds, idx, deleted_keys_by_mol=sub_del,
                max_candidates_per_mol=120, paired_cap_per_seed=32, include_paired=True, processes=1,
            )
            for m in glyco_hit_not_s2:
                k_dr_s1_extra[m] = (
                    {r["key"] for r in v1.get(m, ())}
                    | {r["key"] for r in v2.get(m, ())}
                    | {r["key"] for r in vr.get(m, ())}
                )

        dr_s1_official = json.loads((ROOT / "pipeline/results/track3_deep_reach/stage1_reach_np04.json").read_text())
        ds_rec = Counter()
        ds_rec["n"] = len(ds_mols)
        ds_rec["cands_glyco_parent"] = s_vp["total_candidates"]
        ds_rec["cands_glyco_core"] = s_vc["total_candidates"]
        ds_rec["dr_stage1"] = int(dr_s1_official[ds]["union"])

        for mid in ds_mols:
            tk = del_map[mid]
            kp = {r["key"] for r in vp.get(mid, ())}
            kc = {r["key"] for r in vc.get(mid, ())}
            k_dr_s2 = {r["key"] for r in dr_s2_mB.get(mid, ())}

            hp = bool(kp & tk)
            hc = bool(kc & tk)
            hg = hp or hc
            h_dr_s2 = bool(k_dr_s2 & tk)
            h_dr_s1_hit = h_dr_s2 or bool(k_dr_s1_extra.get(mid, set()) & tk)

            ds_rec["glyco_parent"] += int(hp)
            ds_rec["glyco_core"] += int(hc)
            ds_rec["glyco_union"] += int(hg)
            ds_rec["dr_stage2"] += int(h_dr_s2)
            ds_rec["union_with_dr_s2"] += int(hg or h_dr_s2)
            ds_rec["disjoint_vs_dr_s1"] += int(hg and not h_dr_s1_hit)
            ds_rec["disjoint_vs_dr_s2"] += int(hg and not h_dr_s2)
            ds_rec["parent_disjoint_vs_dr_s1"] += int(hp and not h_dr_s1_hit)
            ds_rec["core_disjoint_vs_dr_s1"] += int(hc and not h_dr_s1_hit)

            if hg and not h_dr_s1_hit:
                for r in (*vp.get(mid, ()), *vc.get(mid, ())):
                    if r["key"] in tk:
                        cat_hits_disjoint_s1[r.get("reaction_category", "unknown")] += 1
                        rxn_hits_disjoint_s1[r.get("best_reaction", "unknown")] += 1
                        break
            if hg and not h_dr_s2:
                for r in (*vp.get(mid, ()), *vc.get(mid, ())):
                    if r["key"] in tk:
                        cat_hits_disjoint_s2[r.get("reaction_category", "unknown")] += 1
                        break

        ds_rec["union_with_dr_s1"] = ds_rec["dr_stage1"] + ds_rec["disjoint_vs_dr_s1"]

        results[ds] = dict(ds_rec)
        results[ds]["sec_glyco_parent"] = round(s_gp["seconds"] + s_vp["seconds"], 1)
        results[ds]["sec_glyco_core"] = round(s_vc["seconds"], 1)
        tot.update(ds_rec)
        print(
            f"[{ds}] n={ds_rec['n']} | glyco_parent={ds_rec['glyco_parent']} | glyco_core={ds_rec['glyco_core']} "
            f"| glyco_union={ds_rec['glyco_union']} ({100*ds_rec['glyco_union']/ds_rec['n']:.1f}%) "
            f"| dr_s1={ds_rec['dr_stage1']} ({100*ds_rec['dr_stage1']/ds_rec['n']:.1f}%) "
            f"| DISJOINT vs dr_s1=+{ds_rec['disjoint_vs_dr_s1']} (parent=+{ds_rec['parent_disjoint_vs_dr_s1']}, core=+{ds_rec['core_disjoint_vs_dr_s1']}) "
            f"-> UNION={ds_rec['union_with_dr_s1']} ({100*ds_rec['union_with_dr_s1']/ds_rec['n']:.1f}%) "
            f"| DISJOINT vs dr_s2=+{ds_rec['disjoint_vs_dr_s2']}",
            flush=True,
        )

    results["total_np_0_4"] = dict(tot)
    results["disjoint_s1_by_category"] = dict(cat_hits_disjoint_s1.most_common())
    results["disjoint_s1_by_reaction"] = dict(rxn_hits_disjoint_s1.most_common())
    results["disjoint_s2_by_category"] = dict(cat_hits_disjoint_s2.most_common())
    print(
        f"\n[TOTAL np_0_4] n={tot['n']} | glyco_parent={tot['glyco_parent']} | glyco_core={tot['glyco_core']} "
        f"| glyco_union={tot['glyco_union']} ({100*tot['glyco_union']/tot['n']:.1f}%) "
        f"| dr_s1={tot['dr_stage1']} ({100*tot['dr_stage1']/tot['n']:.1f}%) "
        f"| DISJOINT vs dr_s1=+{tot['disjoint_vs_dr_s1']} (parent=+{tot['parent_disjoint_vs_dr_s1']}, core=+{tot['core_disjoint_vs_dr_s1']}) "
        f"-> UNION={tot['union_with_dr_s1']} ({100*tot['union_with_dr_s1']/tot['n']:.1f}%) "
        f"| DISJOINT vs dr_s2=+{tot['disjoint_vs_dr_s2']} | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    print(f"Disjoint vs dr_s1 by category: {dict(cat_hits_disjoint_s1.most_common())}", flush=True)
    print(f"Disjoint vs dr_s1 by reaction: {dict(rxn_hits_disjoint_s1.most_common(20))}", flush=True)

    out_p = Path(__file__).resolve().parent / "stage1_reach_np04.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
