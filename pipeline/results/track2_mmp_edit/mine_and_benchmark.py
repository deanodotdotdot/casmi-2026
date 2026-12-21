"""Step 2 & 3: Mine leak-free COCONUT 2.0 MMP transform library and benchmark Stage-1 Condition B
disjoint rescues on the 307 np_0_4 (26 Enveda) molecules missed by deep_reach + glyco_recomb.

Strictly dev04 (np_0_4) only — ZERO reads of CASMI 2022 transfer or CASMI 2017.
"""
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

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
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
    p = argparse.ArgumentParser()
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--max-coconut-mols", type=int, default=None)
    p.add_argument("--top-n-deltas", type=int, default=200)
    p.add_argument("--min-modcos", type=float, default=0.45)
    p.add_argument("--reuse-lib", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    cache_dir = OUT / "track2_mmp_edit"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / "coconut_mmp_lib.json"

    # 1. Mine (or reload) strictly leak-free COCONUT 2.0 MMP library
    if args.reuse_lib and lib_path.exists():
        print(f"Reloading existing MMP library from {lib_path}", flush=True)
        lib_data = json.loads(lib_path.read_text(encoding="utf-8"))
    else:
        print(f"Mining strictly leak-free COCONUT 2.0 MMP library (processes={args.processes})...", flush=True)
        lib_data = MEG.mine_coconut_mmp_library(
            max_coconut_mols=args.max_coconut_mols,
            processes=args.processes,
            min_pair_count=5,
            top_k_delta0_swap=600,
            top_k_r_swap=4000,
            top_k_h_add=800,
            top_k_r_del=800,
        )
        lib_path.write_text(json.dumps(lib_data, indent=2) + "\n", encoding="utf-8")
        print(
            f"Mined {lib_data['counts']['n_total_transforms']} transforms across "
            f"{lib_data['counts']['n_unique_deltas']} unique ΔFormulas "
            f"(excluded {lib_data['provenance']['n_banned_excluded']} banned keys, "
            f"casmi_files_read={lib_data['provenance']['casmi_files_read']}) in "
            f"{lib_data['provenance']['elapsed_sec']}s",
            flush=True,
        )

    mmp_lib = MEG.MMPLibrary(lib_data)

    # Write compact library summary into pipeline/results/track2_mmp_edit/
    res_dir = Path(__file__).resolve().parent
    lib_summary = {
        "version": lib_data["version"],
        "provenance": lib_data["provenance"],
        "counts": lib_data["counts"],
        "top_15_delta0_swaps": [
            t for t in lib_data["transforms"] if t["type"] == "r_swap" and all(x == 0 for x in t["delta"])
        ][:15],
        "top_15_nonzero_r_swaps": [
            t for t in lib_data["transforms"] if t["type"] == "r_swap" and any(x != 0 for x in t["delta"])
        ][:15],
        "top_15_h_adds": [t for t in lib_data["transforms"] if t["type"] == "h_add"][:15],
        "top_15_r_dels": [t for t in lib_data["transforms"] if t["type"] == "r_del"][:15],
    }
    (res_dir / "mmp_library_summary.json").write_text(json.dumps(lib_summary, indent=2) + "\n", encoding="utf-8")

    # 2. Load the exact 307 missed np_0_4 molecules from Step 1
    misses_path = cache_dir / "misses_np04.json"
    if not misses_path.exists():
        raise FileNotFoundError(f"Missing {misses_path}; run audit_misses.py first.")
    missed_records = json.loads(misses_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(missed_records)} missed np_0_4 molecules from {misses_path}", flush=True)

    # Load cube + truth + Reference + Index + RefParentIndex
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(NP_DATASETS, base=base)
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)

    # Group missed records by dataset
    missed_by_ds: dict[str, list[dict]] = {ds: [] for ds in NP_DATASETS}
    for rec in missed_records:
        missed_by_ds[rec["dataset"]].append(rec)

    ds_results: dict[str, dict] = {}
    all_rescues: list[dict] = []
    tot = Counter()

    for ds in NP_DATASETS:
        ds_mols_all = sorted(molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str).tolist())
        ds_mols_all = [m for m in ds_mols_all if truth.get(m)]
        n_total_ds = len(ds_mols_all)

        ds_misses = missed_by_ds[ds]
        miss_mids = [r["molecule_id"] for r in ds_misses]
        del_map = {r["molecule_id"]: set(r["truth_keys"]) for r in ds_misses}
        top_formulas = {r["molecule_id"]: list(r["top_formulas"]) for r in ds_misses}
        seeds_B = {r["molecule_id"]: list(r["seeds_B"]) for r in ds_misses}

        # Load spectra & hide_noref strictly for miss_mids
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, miss_mids)
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, miss_mids, ref)

        # Mode A: ΔF = 0 same-formula MMP swaps on Top-5 Condition B known seeds
        cands_a, stats_a = MEG.generate_mmp_seed_edits(
            seeds_B,
            idx,
            mmp_lib,
            deleted_keys_by_mol=del_map,
            max_candidates_per_mol=64,
            max_products_per_seed=24,
        )

        # Mode B: ΔF != 0 spectrum-grounded MMP edits on reference/ parents
        parents_b, stats_bp = MEG.find_mmp_grounded_parents(
            miss_mids,
            top_formulas,
            flat_spec,
            ref,
            pidx,
            mmp_lib,
            hidden=hidden,
            excluded_parent_keys_by_mol=del_map,
            top_n_deltas=args.top_n_deltas,
            max_parents_per_mol=16,
            min_modcos=args.min_modcos,
        )
        cands_b, stats_bg = MEG.generate_mmp_parent_edits(
            parents_b,
            idx,
            mmp_lib,
            deleted_keys_by_mol=del_map,
            max_candidates_per_mol=64,
            max_products_per_parent=16,
        )

        hit_a = 0
        hit_b = 0
        hit_union = 0
        tx_type_hits = Counter()

        for r in ds_misses:
            mid = r["molecule_id"]
            tk = del_map[mid]
            rows_a = cands_a.get(mid, ())
            rows_b = cands_b.get(mid, ())
            ha_rows = [x for x in rows_a if x["key"] in tk]
            hb_rows = [x for x in rows_b if x["key"] in tk]
            ha = bool(ha_rows)
            hb = bool(hb_rows)
            hit_a += int(ha)
            hit_b += int(hb)
            if ha or hb:
                hit_union += 1
                best_hit = hb_rows[0] if hb_rows else ha_rows[0]
                tx_type_hits[best_hit["mmp_type"]] += 1
                all_rescues.append({
                    "dataset": ds,
                    "molecule_id": mid,
                    "hit_mode_a": ha,
                    "hit_mode_b": hb,
                    "best_source": best_hit["source"],
                    "mmp_type": best_hit["mmp_type"],
                    "mmp_tx": best_hit["mmp_tx"],
                    "mmp_count": best_hit["mmp_count"],
                    "parent_modcos": best_hit.get("parent_modcos", None),
                })

        # Theoretical 100%-oracle Stage-2 Net@25% ceiling (Rank 4 -> MRR=0.25, H=0)
        oracle_net25 = round(0.25 * (hit_union * 0.25 / max(1, n_total_ds)), 5)
        ds_rec = {
            "n_total": n_total_ds,
            "n_missed_by_dr_glyco": len(ds_misses),
            "disjoint_mode_a_df0": hit_a,
            "disjoint_mode_b_ref": hit_b,
            "disjoint_union": hit_union,
            "disjoint_pct_of_missed": round(100.0 * hit_union / max(1, len(ds_misses)), 2),
            "oracle_net25_ceiling": oracle_net25,
            "cands_mode_a": stats_a["total_candidates"],
            "cands_mode_b": stats_bg["total_candidates"],
            "pairs_scored_mode_b": stats_bp["n_pairs_scored"],
            "sec_mode_a": stats_a["seconds"],
            "sec_mode_b": round(stats_bp["seconds"] + stats_bg["seconds"], 2),
            "tx_type_hits": dict(tx_type_hits),
        }
        ds_results[ds] = ds_rec
        tot["n_total"] += n_total_ds
        tot["n_missed_by_dr_glyco"] += len(ds_misses)
        tot["disjoint_mode_a_df0"] += hit_a
        tot["disjoint_mode_b_ref"] += hit_b
        tot["disjoint_union"] += hit_union
        tot["cands_mode_a"] += stats_a["total_candidates"]
        tot["cands_mode_b"] += stats_bg["total_candidates"]
        print(
            f"[{ds}] missed={len(ds_misses)}/{n_total_ds} | ModeA(ΔF=0)=+{hit_a} ({stats_a['total_candidates']} cands) "
            f"| ModeB(Ref ΔF!=0)=+{hit_b} ({stats_bg['total_candidates']} cands) "
            f"| UNION=+{hit_union} ({ds_rec['disjoint_pct_of_missed']:.1f}% of missed, oracle Net@25%={oracle_net25:+.5f})",
            flush=True,
        )

    tot_oracle_net25 = round(0.25 * (tot["disjoint_union"] * 0.25 / max(1, tot["n_total"])), 5)
    env_rescues = ds_results["enveda_natural_products"]["disjoint_union"]
    np_rescues = tot["disjoint_union"]
    go_stage2 = (np_rescues >= 30) or (env_rescues >= 4)

    bench_report = {
        "datasets": ds_results,
        "total_np_0_4": {
            "n_total": tot["n_total"],
            "n_missed_by_dr_glyco": tot["n_missed_by_dr_glyco"],
            "disjoint_mode_a_df0": tot["disjoint_mode_a_df0"],
            "disjoint_mode_b_ref": tot["disjoint_mode_b_ref"],
            "disjoint_union": np_rescues,
            "disjoint_pct_of_missed": round(100.0 * np_rescues / max(1, tot["n_missed_by_dr_glyco"]), 2),
            "oracle_net25_ceiling": tot_oracle_net25,
            "cands_mode_a": tot["cands_mode_a"],
            "cands_mode_b": tot["cands_mode_b"],
        },
        "go_stage2": go_stage2,
        "decision_rule": "GO if np_0_4 disjoint >= +30 or enveda_0_4 disjoint >= +4; else 0-CU INCONCLUSIVE stop",
        "rescues": all_rescues,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = res_dir / "stage1_mmp_disjoint_np04.json"
    out_p.write_text(json.dumps(bench_report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[TOTAL np_0_4] disjoint=+{np_rescues}/{tot['n_missed_by_dr_glyco']} "
        f"(Enveda=+{env_rescues}/{ds_results['enveda_natural_products']['n_missed_by_dr_glyco']}) "
        f"| oracle Net@25% ceiling={tot_oracle_net25:+.5f} | go_stage2={go_stage2} | elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    print(f"Wrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
