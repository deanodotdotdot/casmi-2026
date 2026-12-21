"""Stage-1 Condition B reach & overlap measurement on np_0_4 (dev folds 0-4 only; zero CASMI)."""
from __future__ import annotations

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
from pipeline.formula_to_isomer import deep_reach_gen as DRG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

NP_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)


def main() -> int:
    t0 = time.time()
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(NP_DATASETS, base=base)

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    print(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,} in {pidx.seconds_to_build}s)", flush=True)

    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", NP_DATASETS, ("noref",))

    results: dict[str, dict] = {}
    tot = {
        "n": 0,
        "vnp1": 0,
        "vnp2": 0,
        "regio_base": 0,
        "regio_paired": 0,
        "regio_all": 0,
        "vnp1_or_vnp2": 0,
        "vnp1_or_regio": 0,
        "union": 0,
        "vnp2_only_vs_vnp1": 0,
        "vnp2_only_vs_vnp1_regio": 0,
        "paired_only_vs_regio_base": 0,
        "paired_only_vs_all": 0,
        "cands_vnp1": 0,
        "cands_vnp2": 0,
        "cands_regio": 0,
    }

    for ds in NP_DATASETS:
        m_mask = (molecules["dataset"].astype(str) == ds) & molecules["in_np_0_4"].to_numpy(dtype=bool) if "in_np_0_4" in molecules.columns else (molecules["dataset"].astype(str) == ds)
        # Filter strictly to dev04 molecules present in cube for this dataset
        ds_mols = sorted(molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str).tolist())
        # Keep only molecules with ground truth in truth (matches np_0_4 = 1,029)
        ds_mols = [m for m in ds_mols if truth.get(m)]
        bdir = base_dirs[(ds, "noref")]
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {str(mid): grp.sort_values("rank", kind="mergesort") for mid, grp in rk_df.groupby("molecule_id", sort=False)}

        # Top-2 formulas per molecule (from Condition B baseline, i.e., answer removed)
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
            # Top-2 unique formula_keys by formula_rank
            seen_f: list[int] = []
            for fk in df_b.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
                fki = int(fk)
                if fki not in seen_f:
                    seen_f.append(fki)
                    if len(seen_f) >= 2:
                        break
            top_formulas[mid] = seen_f
            # Top-5 seeds for regio_swap (Condition B)
            s_rows = []
            for r_i, (_, row) in enumerate(df_b.head(5).iterrows(), start=1):
                s_rows.append({
                    "smiles": str(row["smiles"]),
                    "formula_key": int(row["formula_key"]),
                    "rank": r_i,
                    "score": float(row["score"]),
                    "key": str(row["key"]),
                })
            seeds_B[mid] = s_rows

        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, ds_mols)
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, ds_mols, ref)

        # 1. Track 2A 1-step (min_modcos=0.45 for Stage-1 reach, max_virtual=24)
        p1, s1p = VNG.find_grounded_parents(
            ds_mols, top_formulas, flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=del_map,
            max_parents_per_mol=12, min_modcos=0.45,
        )
        v1, s1g = VNG.generate_grounded_virtual_candidates(
            p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=24, processes=7,
        )

        # 2. 2-step biosynthetic chains (min_modcos=0.45, max_parents=8, max_virtual=24)
        p2, s2p = DRG.find_grounded_2step_parents(
            ds_mols, top_formulas, flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=del_map,
            max_parents_per_mol=8, min_modcos=0.45,
        )
        v2, s2g = DRG.generate_grounded_2step_candidates(
            p2, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=24, processes=7,
        )

        # 3. Scaffold-preserving regioisomer + paired FG swap
        vr, s3g = DRG.generate_regio_swap_candidates(
            seeds_B, idx, deleted_keys_by_mol=del_map,
            max_candidates_per_mol=120, paired_cap_per_seed=32, include_paired=True, processes=7,
        )

        # Compute hit & overlap table
        ds_rec = {k: 0 for k in tot}
        ds_rec["n"] = len(ds_mols)
        ds_rec["cands_vnp1"] = s1g["total_virtual_candidates"]
        ds_rec["cands_vnp2"] = s2g["total_2step_candidates"]
        ds_rec["cands_regio"] = s3g["total_regio_candidates"]
        ds_rec["sec_vnp1"] = round(s1p["seconds"] + s1g["seconds"], 1)
        ds_rec["sec_vnp2"] = round(s2p["seconds"] + s2g["seconds"], 1)
        ds_rec["sec_regio"] = round(s3g["seconds"], 1)

        for mid in ds_mols:
            tk = del_map[mid]
            k1 = {r["key"] for r in v1.get(mid, ())}
            k2 = {r["key"] for r in v2.get(mid, ())}
            kr_all = {r["key"] for r in vr.get(mid, ())}
            kr_base = {r["key"] for r in vr.get(mid, ()) if r.get("regio_subfamily") == "regio_base"}
            kr_pair = {r["key"] for r in vr.get(mid, ()) if "paired_fg_swap" in r.get("families", ())}

            h1 = bool(k1 & tk)
            h2 = bool(k2 & tk)
            hrb = bool(kr_base & tk)
            hrp = bool(kr_pair & tk)
            hra = bool(kr_all & tk)

            ds_rec["vnp1"] += int(h1)
            ds_rec["vnp2"] += int(h2)
            ds_rec["regio_base"] += int(hrb)
            ds_rec["regio_paired"] += int(hrp)
            ds_rec["regio_all"] += int(hra)
            ds_rec["vnp1_or_vnp2"] += int(h1 or h2)
            ds_rec["vnp1_or_regio"] += int(h1 or hra)
            ds_rec["union"] += int(h1 or h2 or hra)
            ds_rec["vnp2_only_vs_vnp1"] += int(h2 and not h1)
            ds_rec["vnp2_only_vs_vnp1_regio"] += int(h2 and not h1 and not hra)
            ds_rec["paired_only_vs_regio_base"] += int(hrp and not hrb)
            ds_rec["paired_only_vs_all"] += int(hrp and not hrb and not h1 and not h2)

        results[ds] = ds_rec
        for k in tot:
            tot[k] += ds_rec[k]
        print(
            f"[{ds}] n={ds_rec['n']} | vnp1={ds_rec['vnp1']} ({100*ds_rec['vnp1']/ds_rec['n']:.1f}%) "
            f"| vnp2={ds_rec['vnp2']} ({100*ds_rec['vnp2']/ds_rec['n']:.1f}%, +{ds_rec['vnp2_only_vs_vnp1']} vs vnp1, +{ds_rec['vnp2_only_vs_vnp1_regio']} vs vnp1+regio) "
            f"| regio={ds_rec['regio_all']} (base={ds_rec['regio_base']}, pair_new=+{ds_rec['paired_only_vs_regio_base']}, pair_disjoint=+{ds_rec['paired_only_vs_all']}) "
            f"| UNION={ds_rec['union']} ({100*ds_rec['union']/ds_rec['n']:.1f}%) "
            f"| times: {ds_rec['sec_vnp1']}s/{ds_rec['sec_vnp2']}s/{ds_rec['sec_regio']}s",
            flush=True,
        )

    results["total_np_0_4"] = tot
    print(
        f"\n[TOTAL np_0_4] n={tot['n']} | vnp1={tot['vnp1']} ({100*tot['vnp1']/tot['n']:.1f}%) "
        f"| vnp2={tot['vnp2']} ({100*tot['vnp2']/tot['n']:.1f}%, +{tot['vnp2_only_vs_vnp1']} vs vnp1, +{tot['vnp2_only_vs_vnp1_regio']} vs vnp1+regio) "
        f"| regio={tot['regio_all']} ({100*tot['regio_all']/tot['n']:.1f}%, base={tot['regio_base']}, pair_new=+{tot['paired_only_vs_regio_base']}, pair_disjoint=+{tot['paired_only_vs_all']}) "
        f"| vnp1+regio={tot['vnp1_or_regio']} ({100*tot['vnp1_or_regio']/tot['n']:.1f}%) "
        f"| UNION={tot['union']} ({100*tot['union']/tot['n']:.1f}%) "
        f"| elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    out_p = Path(__file__).resolve().parent / "stage1_reach_np04.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
