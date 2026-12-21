"""PG-06 Bucket 1 — Parent-Pool Proximity Audit (839k COCONUT + Reference Library).

For every non-CASMI dev04 target (enveda_0_4, timsbench, public_np, gnps_0_4; folds 0-4):
  1. Builds the combined parent pool:
     - 419,506 unique leak-free unmeasured COCONUT 2.0 parents (`coconut_glacier_parents.parquet`)
     - Reference-library parents (`RefParentIndex`, `#51a` e180-excluded)
  2. Reuses precomputed stereo-stripped Morgan-4096 FPs from `build/w13_unified_timstof_pack/`
     (`morgan4096_packed.npy` + `molecules.parquet`), computing Morgan-4096 on CPU only for
     any ref parents absent from `molecules.parquet` and for the 3,370 dev04 targets.
  3. Enforces STRICT Condition-B self-IK14 exclusion per target molecule.
  4. Finds the top-5 closest structural neighbors in the combined pool (plus COCONUT-only and
     Ref-only best Tanimoto), formula-difference delta, |ΔMW|, and whether ΔF is in `UNIQUE_DELTAS`.
  5. Classifies every target and every Condition-B miss as:
     `close_parent_exists (Tanimoto >= 0.60, |ΔMW| <= 180 Da)` vs `true_scaffold_orphan`.

Outputs:
  - `pipeline/results/pregate_pg06_reach_funnel_oracle/bucket1_parent_proximity.json`
  - `build/pregate_pg06_reach_funnel_oracle/bucket1_top5_parents.parquet` (reused by Buckets 2 & 3)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.results.pregate_pg06_reach_funnel_oracle import common as C

N_WORKERS = 8
TOP_K = 5


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _format_delta(d_vec: np.ndarray) -> str:
    parts = []
    for el, cnt in zip(rules.ELEMENTS, d_vec.tolist()):
        if cnt > 0:
            parts.append(f"+{el}{cnt if cnt > 1 else ''}")
        elif cnt < 0:
            parts.append(f"-{el}{-cnt if cnt < -1 else ''}")
    return "".join(parts) if parts else "0"


def build_combined_parent_pool() -> tuple[pd.DataFrame, np.ndarray]:
    """Return (pool_df, pool_fps_u8) deduplicated by ik14 with source flags `in_coconut_p59` & `in_ref_lib`."""
    t0 = time.time()
    _log("Loading 839k COCONUT parents metadata (unique ik14)...")
    coco_t = pq.read_table(
        C.COCONUT_PARENTS_PQ,
        columns=["ik14", "smiles", "formula_key", "exact_mass"],
    )
    coco_df = coco_t.to_pandas().drop_duplicates(subset=["ik14"], keep="first").reset_index(drop=True)
    coco_df["ik14"] = coco_df["ik14"].astype(str).str[:14]
    coco_df["in_coconut_p59"] = True
    coco_df["in_ref_lib"] = False
    _log(f"  COCONUT unique ik14s: {len(coco_df):,}")

    _log("Loading RefParentIndex (#51a e180-excluded)...")
    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    e180 = C.load_e180_keys()
    pidx = VNG.RefParentIndex(idx, ref, exclude_keys=e180)
    ref_ik14 = [str(k)[:14] for k in pidx.keys]
    ref_fks = pidx.formula_keys_all.astype(np.uint64)
    ref_masses = rules.mass_of(rules.unpack_keys(ref_fks)).astype(np.float64)
    ref_df = pd.DataFrame({
        "ik14": ref_ik14,
        "smiles": pidx.smiles,
        "formula_key": ref_fks,
        "exact_mass": ref_masses,
        "in_coconut_p59": False,
        "in_ref_lib": True,
    }).drop_duplicates(subset=["ik14"], keep="first").reset_index(drop=True)
    _log(f"  RefParentIndex unique ik14s (e180-excluded): {len(ref_df):,}")

    # Merge on ik14
    coco_iks = set(coco_df["ik14"].tolist())
    ref_iks = set(ref_df["ik14"].tolist())
    overlap = coco_iks & ref_iks
    coco_df["in_ref_lib"] = coco_df["ik14"].isin(overlap)
    ref_only = ref_df[~ref_df["ik14"].isin(coco_iks)].copy()
    pool_df = pd.concat([coco_df, ref_only], ignore_index=True)
    _log(f"  Combined unique parent pool: {len(pool_df):,} (overlap={len(overlap):,}, ref_only={len(ref_only):,})")

    # Map precomputed Morgan-4096 from w13_unified_timstof_pack
    _log("Mapping precomputed morgan4096_packed.npy from w13_unified_timstof_pack...")
    pack_mols = pq.read_table(C.PACK_DIR / "molecules.parquet", columns=["mol_idx", "ik14"]).to_pandas()
    ik_to_pack = dict(zip(pack_mols["ik14"].astype(str).str[:14], pack_mols["mol_idx"].astype(np.int64)))
    pack_fps = np.load(C.PACK_DIR / "morgan4096_packed.npy", mmap_mode="r")

    n_pool = len(pool_df)
    pool_fps = np.zeros((n_pool, 512), dtype=np.uint8)
    hit_pool_pos: list[int] = []
    hit_pack_idx: list[int] = []
    miss_pool_pos: list[int] = []
    miss_smiles: list[str] = []

    for i, (ik, smi) in enumerate(zip(pool_df["ik14"].tolist(), pool_df["smiles"].tolist())):
        pidx_m = ik_to_pack.get(ik)
        if pidx_m is not None:
            hit_pool_pos.append(i)
            hit_pack_idx.append(pidx_m)
        else:
            miss_pool_pos.append(i)
            miss_smiles.append(str(smi))

    _log(f"  Pack FP hits: {len(hit_pool_pos):,} / {n_pool:,}; computing missing FPs: {len(miss_pool_pos):,}")
    if hit_pool_pos:
        # Chunked copy to keep peak RAM modest
        hp = np.asarray(hit_pool_pos, dtype=np.int64)
        hk = np.asarray(hit_pack_idx, dtype=np.int64)
        for s in range(0, len(hp), 65536):
            pool_fps[hp[s : s + 65536]] = pack_fps[hk[s : s + 65536]]

    if miss_pool_pos:
        miss_fps = C.smiles_to_morgan4096_packed(miss_smiles, n_workers=N_WORKERS)
        pool_fps[np.asarray(miss_pool_pos, dtype=np.int64)] = miss_fps

    _log(f"  Parent pool FP matrix ready: {pool_fps.shape} ({time.time() - t0:.1f}s)")
    return pool_df, pool_fps


def summarize_slice(df: pd.DataFrame) -> dict[str, Any]:
    n = len(df)
    if n == 0:
        return {"n": 0}
    t1 = df["top1_tanimoto"].to_numpy(np.float64)
    dmw = np.abs(df["top1_delta_mw"].to_numpy(np.float64))
    close_60 = (t1 >= 0.60) & (dmw <= 180.0)
    close_70 = (t1 >= 0.70) & (dmw <= 180.0)
    close_50 = (t1 >= 0.50) & (dmw <= 180.0)
    return {
        "n": int(n),
        "close_parent_exists_t60_mw180": int(close_60.sum()),
        "close_parent_rate_t60_mw180": round(float(close_60.mean()), 4),
        "true_scaffold_orphan": int((~close_60).sum()),
        "true_scaffold_orphan_rate": round(float((~close_60).mean()), 4),
        "close_t70_mw180": int(close_70.sum()),
        "close_t50_mw180": int(close_50.sum()),
        "in_curated_1step_delta_top1": int(df["top1_in_1step_delta"].sum()),
        "in_curated_1step_delta_any_top5": int(df["any_top5_in_1step_delta"].sum()),
        "top1_from_coconut_p59": int(df["top1_in_coconut_p59"].sum()),
        "top1_from_ref_lib": int(df["top1_in_ref_lib"].sum()),
        "median_top1_tanimoto": round(float(np.median(t1)), 4),
        "mean_top1_tanimoto": round(float(np.mean(t1)), 4),
        "p25_top1_tanimoto": round(float(np.percentile(t1, 25)), 4),
        "p75_top1_tanimoto": round(float(np.percentile(t1, 75)), 4),
        "median_abs_delta_mw": round(float(np.median(dmw)), 2),
    }


def main() -> None:
    t0 = time.time()
    C.WORK_BUILD.mkdir(parents=True, exist_ok=True)

    _log("=== PG-06 Bucket 1: Loading non-CASMI dev04 targets ===")
    targets = C.load_dev04_targets(C.ALL_DEV_DATASETS)
    _log(f"Loaded {len(targets):,} dev04 targets across {C.ALL_DEV_DATASETS}")

    _log("Computing stereo-stripped Morgan-4096 FPs for dev04 targets...")
    q_fps = C.smiles_to_morgan4096_packed(targets["answer_smiles"].fillna("").tolist(), n_workers=N_WORKERS)

    pool_df, pool_fps = build_combined_parent_pool()

    # Build strict self-IK14 exclusion list per target
    ik_to_pool_pos: dict[str, list[int]] = {}
    for pi, ik in enumerate(pool_df["ik14"].tolist()):
        ik_to_pool_pos.setdefault(ik, []).append(pi)

    excl_per_q: list[list[int]] = []
    n_self_excluded = 0
    for csv in targets["truth_ik14_csv"].tolist():
        ex: list[int] = []
        for ik in str(csv).split(","):
            if ik in ik_to_pool_pos:
                ex.extend(ik_to_pool_pos[ik])
        n_self_excluded += len(ex)
        excl_per_q.append(ex)
    _log(f"Strict self-IK14 exclusion: {n_self_excluded:,} target-parent self-matches masked across {len(targets):,} queries")

    _log(f"Running vectorized top-{TOP_K} Tanimoto search ({len(targets):,} x {len(pool_df):,})...")
    ts = time.time()
    best_idx, best_sim = C.topk_tanimoto_packed(q_fps, pool_fps, excl_per_q, top_k=TOP_K)
    _log(f"Top-{TOP_K} search finished in {time.time() - ts:.2f}s")

    # Verify 0 self-IK14 leakage in returned top-K
    pool_ik = pool_df["ik14"].tolist()
    pool_smi = pool_df["smiles"].tolist()
    pool_fk = pool_df["formula_key"].to_numpy(np.uint64)
    pool_mw = pool_df["exact_mass"].to_numpy(np.float64)
    pool_coco = pool_df["in_coconut_p59"].to_numpy(bool)
    pool_ref = pool_df["in_ref_lib"].to_numpy(bool)
    curated_delta_set = set(VNG.UNIQUE_DELTAS)

    t_fks = targets["formula_key"].to_numpy(np.uint64)
    t_counts_all = rules.unpack_keys(t_fks)
    t_mws = targets["exact_mass"].to_numpy(np.float64)

    top5_rows: list[dict[str, Any]] = []
    per_mol_rows: list[dict[str, Any]] = []

    for qi, row in enumerate(targets.itertuples(index=False)):
        excl_set = set(str(row.truth_ik14_csv).split(","))
        tc = t_counts_all[qi]
        tmw = float(t_mws[qi])
        any_1step = False
        top1_rec = None

        for rank_k in range(TOP_K):
            pi = int(best_idx[qi, rank_k])
            sim = float(best_sim[qi, rank_k])
            if pi < 0:
                continue
            pik = pool_ik[pi]
            if pik in excl_set:
                raise RuntimeError(f"Self-IK14 leak detected for {row.molecule_id}: {pik}")
            pfk = int(pool_fk[pi])
            pc = rules.unpack_keys(np.array([pfk], dtype=np.uint64))[0]
            d_vec = (tc.astype(np.int64) - pc.astype(np.int64))
            d_tup = tuple(int(x) for x in d_vec.tolist())
            in_1step = d_tup in curated_delta_set
            if in_1step:
                any_1step = True
            dmw = tmw - float(pool_mw[pi])
            rec = {
                "molecule_id": str(row.molecule_id),
                "dataset": str(row.dataset),
                "live_B_hit": bool(row.live_B_hit),
                "rank_k": rank_k + 1,
                "parent_ik14": pik,
                "parent_smiles": pool_smi[pi],
                "parent_formula_key": pfk,
                "parent_exact_mass": float(pool_mw[pi]),
                "in_coconut_p59": bool(pool_coco[pi]),
                "in_ref_lib": bool(pool_ref[pi]),
                "tanimoto": round(sim, 6),
                "delta_mw": round(dmw, 4),
                "delta_formula": _format_delta(d_vec),
                "in_curated_1step_delta": bool(in_1step),
            }
            top5_rows.append(rec)
            if rank_k == 0:
                top1_rec = rec

        per_mol_rows.append({
            "molecule_id": str(row.molecule_id),
            "dataset": str(row.dataset),
            "live_B_hit": bool(row.live_B_hit),
            "top1_tanimoto": top1_rec["tanimoto"] if top1_rec else 0.0,
            "top1_delta_mw": top1_rec["delta_mw"] if top1_rec else 9999.0,
            "top1_delta_formula": top1_rec["delta_formula"] if top1_rec else "",
            "top1_in_1step_delta": top1_rec["in_curated_1step_delta"] if top1_rec else False,
            "any_top5_in_1step_delta": bool(any_1step),
            "top1_in_coconut_p59": top1_rec["in_coconut_p59"] if top1_rec else False,
            "top1_in_ref_lib": top1_rec["in_ref_lib"] if top1_rec else False,
            "top1_parent_ik14": top1_rec["parent_ik14"] if top1_rec else "",
        })

    top5_df = pd.DataFrame(top5_rows)
    top5_pq = C.WORK_BUILD / "bucket1_top5_parents.parquet"
    pq.write_table(pa.Table.from_pandas(top5_df, preserve_index=False), top5_pq)
    _log(f"Wrote {len(top5_df):,} top-5 parent rows -> {top5_pq}")

    mol_df = pd.DataFrame(per_mol_rows)

    # Summarize across datasets and Condition-B live_B misses vs hits
    slices: dict[str, Any] = {}
    for name, mask in (
        ("enveda_0_4_all", mol_df["dataset"] == "enveda_natural_products"),
        ("enveda_0_4_live_B_miss", (mol_df["dataset"] == "enveda_natural_products") & (~mol_df["live_B_hit"])),
        ("enveda_0_4_live_B_hit", (mol_df["dataset"] == "enveda_natural_products") & (mol_df["live_B_hit"])),
        ("timsbench_all", mol_df["dataset"] == "timsbench_plant_standards"),
        ("timsbench_live_B_miss", (mol_df["dataset"] == "timsbench_plant_standards") & (~mol_df["live_B_hit"])),
        ("public_np_all", mol_df["dataset"] == "public_natural_products"),
        ("public_np_live_B_miss", (mol_df["dataset"] == "public_natural_products") & (~mol_df["live_B_hit"])),
        ("np_0_4_all", mol_df["dataset"].isin(C.NP_DATASETS)),
        ("np_0_4_live_B_miss", mol_df["dataset"].isin(C.NP_DATASETS) & (~mol_df["live_B_hit"])),
        ("gnps_0_4_all", mol_df["dataset"] == "gnps_timstof_stress"),
        ("gnps_0_4_live_B_miss", (mol_df["dataset"] == "gnps_timstof_stress") & (~mol_df["live_B_hit"])),
        ("dev_0_4_all", np.ones(len(mol_df), dtype=bool)),
        ("dev_0_4_live_B_miss", ~mol_df["live_B_hit"]),
    ):
        slices[name] = summarize_slice(mol_df[mask])

    # Top-10 most frequent delta_formula among Enveda & NP04 live_B misses with close_parent_exists
    top_deltas: dict[str, list[dict[str, Any]]] = {}
    for label, sub in (
        ("enveda_0_4_live_B_miss_close", mol_df[(mol_df["dataset"] == "enveda_natural_products") & (~mol_df["live_B_hit"]) & (mol_df["top1_tanimoto"] >= 0.60) & (mol_df["top1_delta_mw"].abs() <= 180.0)]),
        ("np_0_4_live_B_miss_close", mol_df[mol_df["dataset"].isin(C.NP_DATASETS) & (~mol_df["live_B_hit"]) & (mol_df["top1_tanimoto"] >= 0.60) & (mol_df["top1_delta_mw"].abs() <= 180.0)]),
    ):
        vc = sub["top1_delta_formula"].value_counts().head(15)
        top_deltas[label] = [{"delta_formula": str(k), "count": int(v)} for k, v in vc.items()]

    report = {
        "bucket": "bucket1_parent_proximity",
        "casmi_files_read": 0,
        "self_ik14_leaks": 0,
        "pool_stats": {
            "total_unique_ik14": int(len(pool_df)),
            "coconut_p59_unique_ik14": int(pool_df["in_coconut_p59"].sum()),
            "ref_lib_unique_ik14_e180_excl": int(pool_df["in_ref_lib"].sum()),
            "n_self_matches_masked": int(n_self_excluded),
        },
        "slices": slices,
        "top_delta_formulas_close_misses": top_deltas,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = C.RES_DIR / "bucket1_parent_proximity.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    for k in ("enveda_0_4_live_B_miss", "np_0_4_live_B_miss", "gnps_0_4_live_B_miss", "dev_0_4_live_B_miss"):
        s = slices[k]
        _log(
            f"  {k}: n={s['n']}, close(T>=0.6,|dMW|<=180)={s['close_parent_exists_t60_mw180']} "
            f"({s['close_parent_rate_t60_mw180']*100:.1f}%), orphan={s['true_scaffold_orphan']} "
            f"({s['true_scaffold_orphan_rate']*100:.1f}%), med_T={s['median_top1_tanimoto']}, "
            f"1step_delta_top1={s['in_curated_1step_delta_top1']}"
        )


if __name__ == "__main__":
    main()
