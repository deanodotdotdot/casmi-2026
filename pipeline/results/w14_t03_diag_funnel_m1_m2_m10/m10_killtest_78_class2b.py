"""W14 T03 M10 — `#78` Kill-Test Count on `boardsim_ac` `Class 2B` Molecules.

On all 1,701 `boardsim_ac` `timstof_np_expanded` primary-pool molecules evaluated under
the exact `Class 2B` (`Class2B_unannot`) masked-annotation regime:
  1. Computes each molecule's exact `Class 2B` base rank (Stage 1 pre-shortlist + Stage 2
     masked prior + Stage 3 Track 1A v2 library match) to identify molecules whose true answer
     sits **below Place 3** (`rank > 3` or unranked / cut before shortlist).
  2. Runs ALL 6 Reach generators (`vnp1`, `vnp2`, `regio_swap`, `glyco_recomb`, `mmp_edit`, `#59v2`)
     with the **known-key filter disabled** (`_NoKnownFilterIndex` returning `(0, 0)` from `span`).
  3. Counts how many `Class 2B` molecules have their true answer sitting below Place 3 AND
     appearing in the generators' output (`T13` drops if `< 5.0%`), with exact counts,
     percentages, and full breakdown by generator source and `timstof_np_expanded` stratum.

0 CU, ZERO CASMI reads.
Outputs:
  - `pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m10_killtest_78_class2b.json`
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.results.w14_t03_diag_funnel_m1_m2_m10 import m1_common as C

N_WORKERS = 4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _NoKnownFilterIndex:
    """Drop-in replacement for `Index` that disables known-key filtering across all Reach generators."""

    def span(self, fk: int) -> tuple[int, int]:
        return (0, 0)


def _extract_keys(
    gen_list: list[dict[str, Any]] | None,
    *,
    exclude_self_seed: bool = False,
) -> tuple[set[str], int]:
    if not gen_list:
        return set(), 0
    keys: set[str] = set()
    n_self_filtered = 0
    for r in gen_list:
        k = str(r.get("key") or "").strip()
        if not k:
            smi = str(r.get("smiles") or "").strip()
            if smi:
                k = structures.competition_key(smi) or ""
        if not k:
            continue
        if exclude_self_seed:
            sk = str(r.get("seed_key") or "").strip()
            if sk and k == sk:
                n_self_filtered += 1
                continue
        keys.add(k)
    return keys, n_self_filtered


def main() -> None:
    t0 = time.time()
    _log("=== W14 T03 M10: #78 Kill-Test Count on boardsim_ac Class 2B Molecules ===")

    manifest_df = C.load_timstof_np_expanded_primary()
    # Build full manifest df (BoardSimContext filters to in_primary_pool == True)
    full_manifest_pq = C.BOARDSIM_CACHE / "timstof_np_expanded.parquet"
    full_manifest = pd.read_parquet(full_manifest_pq) if full_manifest_pq.is_file() else manifest_df
    BAD.assert_no_casmi(full_manifest["dataset"].unique().tolist())

    _log("Initializing BoardSimContext (load_reach=False, load_bdn=False) for exact Class 2B base rankings...")
    ctx = BAC.BoardSimContext(
        full_manifest,
        cache_dir=C.WORK_BUILD / "boardsim_ctx_cache",
        load_reach=False,
        load_bdn=False,
        log=_log,
    )
    spec = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")

    # Step 1: Compute exact Class 2B base rank & top-5 seeds for all 1,701 primary pool molecules
    _log(f"Computing exact Class 2B base ranks for all {len(ctx.prim_df):,} primary-pool molecules...")
    mol_records: list[dict[str, Any]] = []
    seeds_by_ds: dict[str, dict[str, list[dict[str, Any]]]] = {}
    top_f_by_ds: dict[str, dict[str, list[int]]] = {}
    truth_by_ds: dict[str, dict[str, set[str]]] = {}

    for row in ctx.prim_df.itertuples(index=False):
        ds = str(row.dataset)
        mid = str(row.molecule_id)
        info = ctx.mol_info[(ds, mid)]
        tkeys = set(info["truth_keys"])

        df_m, _ = BAC._prepare_molecule_stage1_stage2(ctx, ds, mid, "Class2B_unannot", spec)
        if df_m.empty:
            rank_2b = None
            in_sl_2b = False
            seeds_5: list[dict[str, Any]] = []
            top2_f: list[int] = []
        else:
            lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec, is_twins=False, is_light_le348=info["is_light_le348"])
            mol0 = np.zeros(len(df_m), dtype=np.int64)
            tot_m = np.nan_to_num(df_m["tot_base"].to_numpy(np.float64), nan=-1e9)
            frank_m = df_m["formula_rank"].to_numpy(np.int32)
            perm, _ = rank_score.order(mol0, tot_m, frank_m, lib_m, cut_m)
            keys_ord = df_m["key"].astype(str).to_numpy()[perm]
            rank_2b = None
            for rnk, k in enumerate(keys_ord.tolist(), start=1):
                if k in tkeys:
                    rank_2b = rnk
                    break
            ans_mask = df_m["key"].astype(str).isin(tkeys)
            in_sl_2b = bool(df_m.loc[ans_mask, "in_shortlist"].any()) if ans_mask.any() else False

            # Top-5 Class 2B seeds for regio_swap / glyco_core / mmp_seed
            seeds_5 = []
            for rnk, idx_i in enumerate(perm[:5].tolist(), start=1):
                seeds_5.append({
                    "smiles": str(df_m["smiles"].iat[idx_i]),
                    "formula_key": int(df_m["formula_key"].iat[idx_i]),
                    "rank": rnk,
                    "score": float(tot_m[idx_i]),
                    "key": str(df_m["key"].iat[idx_i]),
                })
            # Top-2 formulas by max formula_llr
            s_f = df_m.groupby("formula_key", sort=False)["formula_llr"].max().sort_values(ascending=False)
            top2_f = [int(x) for x in s_f.index[:2]]

        below_p3 = (rank_2b is None) or (rank_2b > 3)
        mol_records.append({
            "dataset": ds,
            "molecule_id": mid,
            "stratum_source": str(row.stratum_source),
            "rank_2b": rank_2b,
            "in_shortlist_2b": in_sl_2b,
            "below_place3": below_p3,
            "truth_keys": tkeys,
        })
        if below_p3:
            seeds_by_ds.setdefault(ds, {})[mid] = seeds_5
            top_f_by_ds.setdefault(ds, {})[mid] = top2_f
            truth_by_ds.setdefault(ds, {})[mid] = tkeys

    n_total = len(mol_records)
    n_below3 = sum(1 for r in mol_records if r["below_place3"])
    _log(f"Class 2B base ranking complete: {n_below3}/{n_total} ({n_below3 / n_total * 100:.2f}%) sit below Place 3.")

    # Step 2: Run all 6 Reach generators with known-key filter DISABLED on all below-Place-3 molecules
    _log("Loading Reference, RefParentIndex (e180-excluded), MMPLibrary, and PredictedParentIndex (#59v2)...")
    idx_real = Index(INPUTS / "formula_to_isomer/index")
    idx_nofilt = _NoKnownFilterIndex()
    ref = Reference(INPUTS / "isomer_rank/reference")
    e180 = C.load_e180_keys()
    pidx = VNG.RefParentIndex(idx_real, ref, np_only=False, exclude_keys=e180)
    mmp_lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
    pidx_coco = PPI.PredictedParentIndex(C.COCONUT_PARENTS_PQ, polarities=("pos", "neg"))

    cfg = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)

    GEN_SOURCES: tuple[str, ...] = (
        "vnp1",
        "vnp2",
        "regio_swap",
        "glyco_recomb_parent",
        "glyco_recomb_core",
        "mmp_edit_parent",
        "mmp_edit_seed",
        "p59v2",
    )
    hits_by_mol: dict[str, dict[str, bool]] = {}
    n_mmp_self_seed_filtered = 0

    for ds in sorted(seeds_by_ds.keys()):
        C.ensure_non_casmi(ds)
        mids = sorted(seeds_by_ds[ds].keys())
        _log(f"[{ds}] Running all 6 Reach generators (known-key filter OFF) on {len(mids)} below-Place-3 Class 2B mols...")

        eval_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flat_spec = VNS.load_flat_spectra(eval_dir / "spectra" / "spectra.parquet", mids)
        hidden, _ = read_hide(eval_dir / "hide_noref.parquet", mids, ref)
        sub_tf = top_f_by_ds[ds]
        sub_seeds = seeds_by_ds[ds]
        # Self-key exclusion for parent retrieval (under Class 2B noref, own spectrum is hidden in ref,
        # and own key is absent from COCONUT since Class 2B simulates unannotated PubChem-only)
        self_excl = truth_by_ds[ds]

        # 1. vnp1
        p1, _ = VNG.find_grounded_parents(
            mids, sub_tf, flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=self_excl,
            max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos,
        )
        v1_raw, _ = VNG.generate_grounded_virtual_candidates(
            p1, idx_nofilt, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=N_WORKERS,
        )

        # 2. vnp2
        p2, _ = DRW.find_grounded_2step_parents(
            mids, sub_tf, flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=self_excl,
            max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos,
        )
        v2_raw, _ = DRW.generate_raw_2step_candidates(
            p2, idx_nofilt, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=N_WORKERS,
        )

        # 3. regio_swap
        vr_raw, _ = DRW.generate_raw_regio_swap_candidates(
            sub_seeds, idx_nofilt, max_candidates_per_mol=cfg.max_raw_regio_per_mol,
            paired_cap_per_seed=cfg.paired_cap_per_seed, include_paired=cfg.include_paired, processes=N_WORKERS,
        )

        # 4. glyco_recomb (conjugate parent + core recomb)
        pg_c, _ = GR.find_grounded_conjugate_parents(
            mids, sub_tf, flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=self_excl,
        )
        vg_p, _ = GR.generate_conjugate_recomb_candidates(pg_c, idx_nofilt, processes=N_WORKERS)
        vg_c, _ = GR.generate_core_recomb_candidates(sub_seeds, idx_nofilt, processes=N_WORKERS)

        # 5. mmp_edit (parent + seed)
        pm, _ = MEG.find_mmp_grounded_parents(
            mids, sub_tf, flat_spec, ref, pidx, mmp_lib, hidden=hidden, excluded_parent_keys_by_mol=self_excl,
            max_parents_per_mol=12, min_modcos=0.50,
        )
        vm_p, _ = MEG.generate_mmp_parent_edits(
            pm, idx_nofilt, mmp_lib, max_candidates_per_mol=64, max_products_per_parent=8,
        )
        vm_s, _ = MEG.generate_mmp_seed_edits(
            sub_seeds, idx_nofilt, mmp_lib, max_candidates_per_mol=64, max_products_per_seed=12,
        )

        # 6. #59v2 (PredictedParentIndex hybrid_60_mp >= 0.45, max_parents=20, k=20, idx=None disables known filter)
        p59_p, _ = PPI.find_predicted_grounded_parents(
            mids, sub_tf, flat_spec, pidx_coco, excluded_parent_keys_by_mol=self_excl,
            max_parents_per_mol=20, min_modcos=0.45, min_matched_peaks=4, metric="hybrid_60_mp",
        )
        v59, _ = PPI.generate_predicted_parent_candidates(
            p59_p, idx=None, max_virtual_per_mol=20, max_products_per_parent=12,
        )

        src_maps = {
            "vnp1": v1_raw,
            "vnp2": v2_raw,
            "regio_swap": vr_raw,
            "glyco_recomb_parent": vg_p,
            "glyco_recomb_core": vg_c,
            "mmp_edit_parent": vm_p,
            "mmp_edit_seed": vm_s,
            "p59v2": v59,
        }
        for mid in mids:
            tkeys = self_excl[mid]
            row_hits: dict[str, bool] = {}
            for sname, sdict in src_maps.items():
                is_mmp_seed = sname == "mmp_edit_seed"
                gkeys, n_sf = _extract_keys(sdict.get(mid), exclude_self_seed=is_mmp_seed)
                if is_mmp_seed:
                    n_mmp_self_seed_filtered += n_sf
                row_hits[sname] = bool(gkeys & tkeys)
            hits_by_mol[mid] = row_hits

    # Summarize overall and per stratum
    def _summarize(sub_recs: list[dict[str, Any]]) -> dict[str, Any]:
        nt = len(sub_recs)
        b3 = [r for r in sub_recs if r["below_place3"]]
        nb3 = len(b3)
        b3_in_sl = [r for r in b3 if r["in_shortlist_2b"]]
        b3_cut_sl = [r for r in b3 if not r["in_shortlist_2b"]]

        src_counts: dict[str, int] = {s: 0 for s in GEN_SOURCES}
        glyco_any = 0
        mmp_any = 0
        any_live_no_p59 = 0
        any_all = 0
        any_all_in_sl = 0
        any_all_cut_sl = 0

        for r in b3:
            h = hits_by_mol.get(r["molecule_id"], {})
            for s in GEN_SOURCES:
                if h.get(s, False):
                    src_counts[s] += 1
            if h.get("glyco_recomb_parent", False) or h.get("glyco_recomb_core", False):
                glyco_any += 1
            if h.get("mmp_edit_parent", False) or h.get("mmp_edit_seed", False):
                mmp_any += 1
            live_hit = any(h.get(s, False) for s in GEN_SOURCES if s != "p59v2")
            all_hit = live_hit or h.get("p59v2", False)
            if live_hit:
                any_live_no_p59 += 1
            if all_hit:
                any_all += 1
                if r["in_shortlist_2b"]:
                    any_all_in_sl += 1
                else:
                    any_all_cut_sl += 1

        pct_all = (any_all / nt * 100.0) if nt else 0.0
        pct_of_b3 = (any_all / nb3 * 100.0) if nb3 else 0.0
        return {
            "n_total_class2b": nt,
            "n_below_place3": nb3,
            "pct_below_place3": round(nb3 / nt * 100.0, 2) if nt else 0.0,
            "n_below_place3_in_shortlist": len(b3_in_sl),
            "n_below_place3_cut_before_shortlist": len(b3_cut_sl),
            "n_hit_below_place3_any_generator": any_all,
            "pct_of_all_class2b_hit_below_place3": round(pct_all, 2),
            "pct_of_below_place3_hit": round(pct_of_b3, 2),
            "n_hit_below_place3_live_no_p59v2": any_live_no_p59,
            "pct_of_all_class2b_live_no_p59v2": round(any_live_no_p59 / nt * 100.0, 2) if nt else 0.0,
            "n_hit_below_place3_in_shortlist": any_all_in_sl,
            "n_hit_below_place3_cut_before_shortlist": any_all_cut_sl,
            "breakdown_by_generator": {
                **src_counts,
                "glyco_recomb_any": glyco_any,
                "mmp_edit_any": mmp_any,
            },
            "breakdown_pct_of_all_class2b": {
                s: round(c / nt * 100.0, 2) if nt else 0.0
                for s, c in {**src_counts, "glyco_recomb_any": glyco_any, "mmp_edit_any": mmp_any}.items()
            },
            "t13_gate_verdict_5pct_of_all_class2b": "GO" if pct_all >= 5.0 else "DROP",
        }

    overall = _summarize(mol_records)
    by_stratum = {}
    for st_name in ("enveda_0_4", "timsbench", "gnps_timstof_coconut", "gnps_timstof_np_analog"):
        by_stratum[st_name] = _summarize([r for r in mol_records if r["stratum_source"] == st_name])

    report = {
        "diagnostic": "m10_killtest_78_class2b",
        "profile_base_for_class2b_rank": "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1",
        "known_key_filter": "disabled (_NoKnownFilterIndex returning (0,0) from span); self-seed guard cand_key != seed_key on mmp_edit_seed",
        "mmp_self_seed_rows_filtered": int(n_mmp_self_seed_filtered),
        "casmi_files_read": 0,
        "overall_timstof_np_expanded_1701": overall,
        "by_stratum": by_stratum,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = C.RES_DIR / "m10_killtest_78_class2b.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    _log(
        f"  OVERALL (n={overall['n_total_class2b']}): below_p3={overall['n_below_place3']} "
        f"({overall['pct_below_place3']:.2f}%), hit_below_p3_any={overall['n_hit_below_place3_any_generator']} "
        f"({overall['pct_of_all_class2b_hit_below_place3']:.2f}% of all Class 2B, "
        f"{overall['pct_of_below_place3_hit']:.2f}% of below-Place-3) -> T13 GATE: {overall['t13_gate_verdict_5pct_of_all_class2b']}"
    )
    _log(f"  Generator breakdown (hits): {overall['breakdown_by_generator']}")


if __name__ == "__main__":
    main()
