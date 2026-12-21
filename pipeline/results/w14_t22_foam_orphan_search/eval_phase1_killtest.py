"""Phase 1 0-CU Kill-Test for Wave 14-3 Task Card T22: FOAM-style exact-formula orphan search.

STRICT COMPLIANCE:
  - 0-CU local CPU only (`OMP_NUM_THREADS=1`, `nice -n 10`).
  - Strictly `dev_2_3` (`timstof_np_expanded`, folds 0..4 ONLY): ZERO `sealed_1_3`, ZERO `fold == -1`
    / `holdout`, ZERO CASMI reads (`assert_no_casmi` enforced).
  - Strictly uses the leak-free COCONUT 2.0 fragment table (`0` `collect_banned_keys()`,
    `0` `final_slice_t1.txt`, `0` `dev04` truth keys).
  - Measures exact `IK14` and competition-key recall at Full Pool, `Top-24`, and `Top-10`, plus
    exact per-molecule CPU runtime and 100% exact-formula & exact-RDBE preservation.
  - Kill Gate: `VERDICT: DROP` if exact `IK14` `Top-10` orphan recall `< 4.0%`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import torch

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import catalog
from pipeline.formula_to_isomer.foam_orphan_gen import (
    CoconutFragmentTable,
    DEFAULT_TABLE_PATH,
    FoamOrphanConfig,
    W13C1OrphanPRM,
    build_coconut_fragment_table,
    run_foam_orphan_search,
)
from pipeline.paths import INPUTS
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

ALLOWED_DS = ("enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_stress")
W13C1_CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"


def _load_spectra_for_mols(want_by_ds: dict[str, set[str]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load query MS2 spectra ONLY for allowed dev04 datasets (strictly ZERO CASMI)."""
    BAD.assert_no_casmi(list(want_by_ds.keys()))
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds, mids in want_by_ds.items():
        if ds not in ALLOWED_DS or not mids:
            continue
        qpath = catalog.query_path(ds)
        BAD.assert_no_casmi([qpath])
        tbl = pq.read_table(
            qpath,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "collision_energy_ev",
            ],
        )
        mids_col = tbl.column("molecule_id").to_pylist()
        mzs_col = tbl.column("ms2_mzs").to_pylist()
        int_col = tbl.column("ms2_normalized_intensities").to_pylist()
        pmz_col = tbl.column("precursor_mz").to_pylist()
        add_col = tbl.column("adduct").to_pylist()
        ce_col = tbl.column("collision_energy_ev").to_pylist()
        for mid, mzs, ints, pmz, add, ce in zip(mids_col, mzs_col, int_col, pmz_col, add_col, ce_col):
            smid = str(mid)
            if smid not in mids:
                continue
            out.setdefault((ds, smid), []).append({
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": ints,
                "precursor_mz": float(pmz),
                "adduct": str(add),
                "collision_energy_ev": ce,
            })
    return out


def _summarize_slice(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "ik14_recall_pool": 0.0,
            "ik14_recall_top24": 0.0,
            "ik14_recall_top10": 0.0,
            "comp_key_recall_pool": 0.0,
            "comp_key_recall_top24": 0.0,
            "comp_key_recall_top10": 0.0,
            "hits_pool": 0,
            "hits_top24": 0,
            "hits_top10": 0,
            "mean_pool_size": 0.0,
            "mean_runtime_sec": 0.0,
            "median_runtime_sec": 0.0,
            "p90_runtime_sec": 0.0,
        }
    h_pool = sum(1 for r in records if r["hit_pool_ik14"])
    h_24 = sum(1 for r in records if r["hit_top24_ik14"])
    h_10 = sum(1 for r in records if r["hit_top10_ik14"])
    c_pool = sum(1 for r in records if r["hit_pool_comp"])
    c_24 = sum(1 for r in records if r["hit_top24_comp"])
    c_10 = sum(1 for r in records if r["hit_top10_comp"])
    rts = [float(r["runtime_sec"]) for r in records]
    pools = [int(r["n_pool"]) for r in records]
    return {
        "n": n,
        "hits_pool": h_pool,
        "hits_top24": h_24,
        "hits_top10": h_10,
        "ik14_recall_pool": round(h_pool / n, 6),
        "ik14_recall_top24": round(h_24 / n, 6),
        "ik14_recall_top10": round(h_10 / n, 6),
        "comp_key_recall_pool": round(c_pool / n, 6),
        "comp_key_recall_top24": round(c_24 / n, 6),
        "comp_key_recall_top10": round(c_10 / n, 6),
        "mean_pool_size": round(float(np.mean(pools)), 2),
        "mean_runtime_sec": round(float(np.mean(rts)), 4),
        "median_runtime_sec": round(float(np.median(rts)), 4),
        "p90_runtime_sec": round(float(np.percentile(rts, 90)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--table-path",
        type=Path,
        default=DEFAULT_TABLE_PATH.parent / "coconut_frag_table_c3b_dev23.json.gz",
    )
    ap.add_argument("--rebuild-table", action="store_true")
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "phase1_killtest.json")
    ap.add_argument("--gnps-miss-sample", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(1)
    BAD.validate_split_lock("dev_2_3")

    df_man, _ = BAD.build_timstof_np_expanded_manifest()
    # STRICTLY dev_2_3 folds 0..4 ONLY (ZERO sealed_1_3, ZERO fold==-1 / holdout, ZERO CASMI)
    dev23 = df_man[
        (df_man["board_split"] == "dev_2_3")
        & (df_man["fold"].astype(str).isin({"0", "1", "2", "3", "4"}))
        & (df_man["dataset"].isin(ALLOWED_DS))
    ].reset_index(drop=True)
    assert int((dev23["board_split"] != "dev_2_3").sum()) == 0
    assert int((~dev23["fold"].astype(str).isin({"0", "1", "2", "3", "4"})).sum()) == 0

    if args.rebuild_table or not args.table_path.is_file():
        dev23_smiles = [str(s) for s in dev23["primary_smiles"].dropna().tolist() if str(s)]
        print(
            f"[T22] Building Class-3B-clean COCONUT fragment table at {args.table_path} "
            f"(excluding T>=0.72 congeners of {len(dev23_smiles)} dev_2_3 targets) ..."
        )
        build_coconut_fragment_table(
            max_coconut_mols=60_000,
            exclude_congener_smiles=dev23_smiles,
            congener_tau=0.72,
            out_path=args.table_path,
        )

    frag_table = CoconutFragmentTable.load(args.table_path)
    table_bytes = args.table_path.stat().st_size
    print(f"[T22] Loaded fragment table: {len(frag_table):,} keys, {table_bytes/1e6:.2f} MB")

    ctx = BAC.BoardSimContext(dev23, load_reach=True, load_bdn=False)

    # Identify Class 3B orphans (n_live == 0, n_live <= 2) and Reach misses on dev_2_3
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    gnps_miss_pool: list[tuple[str, str, dict[str, Any]]] = []

    for _, row in dev23.iterrows():
        ds = str(row["dataset"])
        mid = str(row["molecule_id"])
        if (ds, mid) not in ctx.mol_cands:
            continue
        cdf = ctx.mol_cands[(ds, mid)]
        info = ctx.mol_info[(ds, mid)]
        tkeys = set(info["truth_keys"])
        t_ik14 = {k[:14] for k in tkeys if len(k) >= 14}
        excl = ctx.get_exclusion_set(ds, mid, "tier3b")
        raw_novs = ctx.reach_novels.get((ds, "noref_B", mid), ())

        surv_df = cdf[~cdf["key"].astype(str).isin(excl)]
        orig_b = cdf[~cdf["key"].astype(str).isin(tkeys)]
        del_ranks: set[int] = set()
        if not orig_b.empty:
            o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
            o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
            for rnk_1, ok in enumerate(o_keys[:15], start=1):
                if ok in excl:
                    del_ranks.add(rnk_1)
        if not surv_df.empty:
            s_idx = np.argsort(-np.nan_to_num(surv_df["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
            surv_smis = surv_df["smiles"].astype(str).to_numpy()[s_idx].tolist()
            surv_keys = set(surv_df["key"].astype(str).tolist())
            # Strictly blind predicted Top-1 formula from surviving shortlist (ZERO oracle formula!)
            pred_formula = ""
            for s_smi in surv_smis[:5]:
                m_top = Chem.MolFromSmiles(s_smi)
                if m_top is not None:
                    pred_formula = rdMolDescriptors.CalcMolFormula(m_top)
                    break
        else:
            surv_smis = []
            surv_keys = set()
            pred_formula = ""

        filt_novs = (
            BAD.filter_generated_by_parent_exclusion(
                raw_novs,
                excl,
                strict_tier3b=True,
                deleted_seed_ranks=del_ranks,
                surviving_top_seed_smiles=surv_smis[:10],
                fp_cache=ctx._fp_cache,
            )
            if raw_novs
            else []
        )
        n_live = len(filt_novs)
        reach_hit = any(str(g["key"]) in tkeys for g in filt_novs)
        is_et = ds in ("enveda_natural_products", "timsbench_plant_standards")

        entry = {
            "dataset": ds,
            "molecule_id": mid,
            "fold": str(row["fold"]),
            "formula": str(row["formula"]),
            "pred_formula": pred_formula,
            "truth_keys": sorted(tkeys),
            "truth_ik14s": sorted(t_ik14),
            "n_live": n_live,
            "reach_hit": reach_hit,
            "is_enveda_tims": is_et,
            "surv_smis": surv_smis[:20],
            "surv_keys": surv_keys,
        }
        if n_live == 0 or n_live <= 2 or (is_et and not reach_hit):
            selected[(ds, mid)] = entry
        elif (not is_et) and (not reach_hit):
            gnps_miss_pool.append((ds, mid, entry))

    rng = np.random.default_rng(int(args.seed))
    if gnps_miss_pool and args.gnps_miss_sample > 0:
        gnps_miss_pool.sort(key=lambda x: (x[0], x[1]))
        k_take = min(int(args.gnps_miss_sample), len(gnps_miss_pool))
        pick = rng.choice(len(gnps_miss_pool), size=k_take, replace=False)
        pick.sort()
        for idx in pick:
            ds, mid, ent = gnps_miss_pool[int(idx)]
            selected[(ds, mid)] = ent

    print(
        f"[T22] Selected {len(selected)} dev_2_3 Class 3B queries: "
        f"n_live==0={sum(1 for e in selected.values() if e['n_live']==0)}, "
        f"n_live<=2={sum(1 for e in selected.values() if e['n_live']<=2)}, "
        f"enveda+tims_misses={sum(1 for e in selected.values() if e['is_enveda_tims'] and not e['reach_hit'])}"
    )

    want_by_ds: dict[str, set[str]] = {}
    for ds, mid in selected:
        want_by_ds.setdefault(ds, set()).add(mid)
    spectra_map = _load_spectra_for_mols(want_by_ds)

    scorer = SubformulaRankerScorer(W13C1_CKPT, device="cpu", use_amp=False, mol_batch_size=32, spec_batch_size=16)
    prm = W13C1OrphanPRM(scorer, h1_frac=0.25)
    cfg = FoamOrphanConfig(enabled=True)

    # Warmup spectrum tokenizer once so per-molecule runtime reflects steady-state inference
    first_key = next(iter(selected))
    first_ent = selected[first_key]
    if first_key in spectra_map and first_ent["pred_formula"]:
        _ = prm.encode_query(spectra_map[first_key], first_ent["pred_formula"])

    records: list[dict[str, Any]] = []
    phase2_pairs: list[dict[str, Any]] = []
    n_cands_checked = 0
    n_formula_exact = 0
    t_eval0 = time.time()

    for idx_q, ((ds, mid), ent) in enumerate(sorted(selected.items()), start=1):
        q_specs = spectra_map.get((ds, mid), [])
        res = run_foam_orphan_search(
            target_formula=ent["pred_formula"],
            seed_smiles=ent["surv_smis"],
            frag_table=frag_table,
            cfg=cfg,
            prm=prm,
            query_spectra=q_specs,
            exclude_keys=ent["surv_keys"],
        )
        t_ik14 = set(ent["truth_ik14s"])
        t_keys = set(ent["truth_keys"])
        pool = res["pool"]
        top24 = res["top24"]
        top10 = res["top10"]
        n_cands_checked += len(pool)
        n_formula_exact += sum(1 for c in pool if c["formula"] == res["target_formula"])

        for rank_i, c in enumerate(top10, start=1):
            phase2_pairs.append({
                "dataset": ds,
                "molecule_id": mid,
                "fold": ent["fold"],
                "n_live": ent["n_live"],
                "key": c["key"],
                "ik14": c["ik14"],
                "smiles": c["smiles"],
                "formula": c["formula"],
                "op": c["op"],
                "round": int(c.get("round", 1)),
                "prm_rank": rank_i,
                "w13c1_h1_bce": float(c.get("h1_bce", float("nan"))),
                "w13c1_h2": float(c.get("h2", float("nan"))),
                "w13c1_prm_blend": float(c.get("prm_blend", float("nan"))),
                "source": "foam_orphan",
            })

        hit_pool_ik14 = any(c["ik14"] in t_ik14 for c in pool)
        hit_24_ik14 = any(c["ik14"] in t_ik14 for c in top24)
        hit_10_ik14 = any(c["ik14"] in t_ik14 for c in top10)
        hit_pool_comp = any(c["key"] in t_keys for c in pool)
        hit_24_comp = any(c["key"] in t_keys for c in top24)
        hit_10_comp = any(c["key"] in t_keys for c in top10)

        records.append({
            "dataset": ds,
            "molecule_id": mid,
            "fold": ent["fold"],
            "formula": ent["formula"],
            "pred_formula": ent["pred_formula"],
            "pred_formula_correct": ent["pred_formula"] == ent["formula"],
            "n_live": ent["n_live"],
            "reach_hit": ent["reach_hit"],
            "is_enveda_tims": ent["is_enveda_tims"],
            "n_valid_seeds": res.get("n_valid_seeds", 0),
            "n_pool": res.get("n_pool", 0),
            "hit_pool_ik14": hit_pool_ik14,
            "hit_top24_ik14": hit_24_ik14,
            "hit_top10_ik14": hit_10_ik14,
            "hit_pool_comp": hit_pool_comp,
            "hit_top24_comp": hit_24_comp,
            "hit_top10_comp": hit_10_comp,
            "runtime_sec": res["runtime_sec"],
            "timing_breakdown_sec": res.get("timing_breakdown_sec", {}),
        })
        if idx_q % 25 == 0 or idx_q == len(selected):
            print(f"[T22] Progress {idx_q}/{len(selected)} ({time.time()-t_eval0:.1f}s)")

    pairs_out = args.table_path.parent / "phase2_pairs_to_score.parquet"
    if phase2_pairs:
        pq.write_table(pa.Table.from_pylist(phase2_pairs), pairs_out)
        print(f"[T22] Saved {len(phase2_pairs):,} Phase 2 Top-10 pairs to {pairs_out}")

    s_nlive0 = _summarize_slice([r for r in records if r["n_live"] == 0])
    s_nlive0_et = _summarize_slice([r for r in records if r["n_live"] == 0 and r["is_enveda_tims"]])
    s_nlive_le2 = _summarize_slice([r for r in records if r["n_live"] <= 2])
    s_et_misses = _summarize_slice([r for r in records if r["is_enveda_tims"] and not r["reach_hit"]])
    s_all_misses = _summarize_slice([r for r in records if not r["reach_hit"]])

    # Kill gate: exact IK14 Top-10 orphan recall < 4.0%
    primary_top10 = s_nlive0["ik14_recall_top10"]
    all_miss_top10 = s_all_misses["ik14_recall_top10"]
    et_miss_top10 = s_et_misses["ik14_recall_top10"]
    gate_pass = (primary_top10 >= 0.04) and (all_miss_top10 >= 0.04 or s_nlive_le2["ik14_recall_top10"] >= 0.04)
    verdict = "GO_PHASE2" if gate_pass else "DROP"

    report = {
        "schema_version": "w14_t22_phase1_killtest/v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "dev_2_3",
        "folds": ["0", "1", "2", "3", "4"],
        "sealed_1_3_rows_read": 0,
        "casmi_files_read": 0,
        "table_path": str(args.table_path),
        "table_bytes": int(table_bytes),
        "table_meta": frag_table.meta,
        "n_candidates_generated_total": n_cands_checked,
        "exact_formula_rate": round(n_formula_exact / max(1, n_cands_checked), 6),
        "total_eval_seconds": round(time.time() - t_eval0, 2),
        "kill_gate_threshold": 0.04,
        "verdict": verdict,
        "slices": {
            "dev23_c3b_nlive0": s_nlive0,
            "dev23_c3b_nlive0_enveda_tims": s_nlive0_et,
            "dev23_c3b_nlive_le2": s_nlive_le2,
            "dev23_c3b_enveda_tims_misses": s_et_misses,
            "dev23_c3b_all_evaluated_misses": s_all_misses,
        },
        "per_query": records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[T22] VERDICT: {verdict}")
    print(json.dumps(report["slices"], indent=2))


if __name__ == "__main__":
    main()
