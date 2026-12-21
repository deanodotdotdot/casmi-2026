"""W14 T03 M1 Bucket 1 — Cluster-Out Parent-Pool Proximity Audit (513k COCONUT + Reference Library).

Adapts PG-06 Bucket 1 with strict `boardsim_ac_data.compute_congener_exclusions(..., regime="tier3b", tau_cluster=0.72)`
(Morgan-2048 Tanimoto >= 0.72 + self-IK14 exclusion) and `filter_generated_by_parent_exclusion(..., strict_tier3b=True)`
on both dev04 slices and the 1,701-molecule `timstof_np_expanded` primary pool.

Outputs:
  - `pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m1_bucket1_parent_proximity.json`
  - `OUT/w14_t03_diag_funnel_m1_m2_m10/m1_bucket1_top5_parents.parquet` (reused by Buckets 2 & 3)
  - `OUT/w14_t03_diag_funnel_m1_m2_m10/m1_targets_cluster_out.parquet` (reused by Buckets 2 & 3)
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
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.results.w14_t03_diag_funnel_m1_m2_m10 import m1_common as C

N_WORKERS = 5
TOP_K = 5
PREFETCH_K = 200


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

    coco_iks = set(coco_df["ik14"].tolist())
    ref_iks = set(ref_df["ik14"].tolist())
    overlap = coco_iks & ref_iks
    coco_df["in_ref_lib"] = coco_df["ik14"].isin(overlap)
    ref_only = ref_df[~ref_df["ik14"].isin(coco_iks)].copy()
    pool_df = pd.concat([coco_df, ref_only], ignore_index=True)
    _log(f"  Combined unique parent pool: {len(pool_df):,} (overlap={len(overlap):,}, ref_only={len(ref_only):,})")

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
    close_50 = (t1 >= 0.50) & (dmw <= 180.0)
    close_40 = (t1 >= 0.40) & (dmw <= 180.0)
    return {
        "n": int(n),
        "close_parent_exists_t60_mw180": int(close_60.sum()),
        "close_parent_rate_t60_mw180": round(float(close_60.mean()), 4),
        "true_scaffold_orphan": int((~close_60).sum()),
        "true_scaffold_orphan_rate": round(float((~close_60).mean()), 4),
        "close_t50_mw180": int(close_50.sum()),
        "close_t50_rate_mw180": round(float(close_50.mean()), 4),
        "close_t40_mw180": int(close_40.sum()),
        "in_curated_1step_delta_top1": int(df["top1_in_1step_delta"].sum()),
        "in_curated_1step_delta_any_top5": int(df["any_top5_in_1step_delta"].sum()),
        "top1_from_coconut_p59": int(df["top1_in_coconut_p59"].sum()),
        "top1_from_ref_lib": int(df["top1_in_ref_lib"].sum()),
        "median_top1_tanimoto": round(float(np.median(t1)), 4),
        "mean_top1_tanimoto": round(float(np.mean(t1)), 4),
        "p25_top1_tanimoto": round(float(np.percentile(t1, 25)), 4),
        "p75_top1_tanimoto": round(float(np.percentile(t1, 75)), 4),
        "median_abs_delta_mw": round(float(np.median(dmw)), 2),
        "median_cluster_excluded_in_prefetch": round(float(np.median(df["n_cluster_excluded"].to_numpy(np.float64))), 1),
    }


def main() -> None:
    t0 = time.time()
    C.WORK_BUILD.mkdir(parents=True, exist_ok=True)

    _log("=== W14 T03 M1 Bucket 1: Loading non-CASMI dev04 targets + strict Tier 3B live filter ===")
    targets, _ = C.load_dev04_targets_cluster_out(C.ALL_DEV_DATASETS, tau_cluster=C.TAU_CLUSTER)
    _log(
        f"Loaded {len(targets):,} dev04 targets | timstof_np_expanded={int(targets['in_timstof_np_expanded'].sum()):,} "
        f"| live_B_hit (AO)={int(targets['live_B_hit'].sum()):,} | live_B_cluster_out_hit (CO)={int(targets['live_B_cluster_out_hit'].sum()):,}"
    )

    targets_pq = C.WORK_BUILD / "m1_targets_cluster_out.parquet"
    pq.write_table(pa.Table.from_pandas(targets, preserve_index=False), targets_pq)

    _log("Computing stereo-stripped Morgan-4096 FPs for dev04 targets...")
    q_fps = C.smiles_to_morgan4096_packed(targets["answer_smiles"].fillna("").tolist(), n_workers=N_WORKERS)
    pool_df, pool_fps = build_combined_parent_pool()
    pool_counts = C.popcount_packed_rows(pool_fps)

    # Self-IK14 exclusion list for initial Morgan-4096 prefetch
    ik_to_pool_pos: dict[str, list[int]] = {}
    for pi, ik in enumerate(pool_df["ik14"].tolist()):
        ik_to_pool_pos.setdefault(ik, []).append(pi)

    excl_per_q: list[list[int]] = []
    for csv in targets["truth_ik14_csv"].tolist():
        ex: list[int] = []
        for ik in str(csv).split(","):
            if ik in ik_to_pool_pos:
                ex.extend(ik_to_pool_pos[ik])
        excl_per_q.append(ex)

    _log(f"Running vectorized Morgan-4096 prefetch top-{PREFETCH_K} ({len(targets):,} x {len(pool_df):,})...")
    ts = time.time()
    best_idx, best_sim = C.topk_tanimoto_packed(q_fps, pool_fps, excl_per_q, top_k=PREFETCH_K)
    _log(f"Prefetch top-{PREFETCH_K} finished in {time.time() - ts:.2f}s")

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

    _log(f"Applying exact Tier 3B compute_congener_exclusions (tau_cluster={C.TAU_CLUSTER}) to select top-{TOP_K} surviving parents...")
    fp_cache: dict[str, Any] = {}
    top5_rows: list[dict[str, Any]] = []
    per_mol_rows: list[dict[str, Any]] = []
    n_fallback_scans = 0
    total_cluster_excluded = 0
    cluster_leaks_verified = 0

    for qi, row in enumerate(targets.itertuples(index=False)):
        excl_self = set(str(row.truth_ik14_csv).split(","))
        tsmi = str(row.answer_smiles or "")
        tc = t_counts_all[qi]
        tmw = float(t_mws[qi])

        # Collect candidate pool indices from prefetch
        cand_pos = [int(x) for x in best_idx[qi].tolist() if int(x) >= 0]
        cand_sims = [float(x) for x, idx_v in zip(best_sim[qi].tolist(), best_idx[qi].tolist()) if int(idx_v) >= 0]

        k2s = {pool_ik[pi]: pool_smi[pi] for pi in cand_pos}
        excl_co = BAD.compute_congener_exclusions(
            excl_self,
            tsmi,
            k2s,
            regime="tier3b",
            tau_cluster=C.TAU_CLUSTER,
            fp_cache=fp_cache,
        )
        surviving = [(pi, sim) for pi, sim in zip(cand_pos, cand_sims) if pool_ik[pi] not in excl_co]
        n_cl_ex = len(cand_pos) - len(surviving)

        # Fallback full scan if fewer than TOP_K survived in the top-200 prefetch
        if len(surviving) < TOP_K:
            n_fallback_scans += 1
            all_sims = C.tanimoto_vector_numpy(q_fps[qi], pool_fps, pool_counts)
            for ex_pi in excl_per_q[qi]:
                all_sims[int(ex_pi)] = -1.0
            ord_all = np.argsort(-all_sims)[:2000]
            ext_k2s = {pool_ik[int(pi)]: pool_smi[int(pi)] for pi in ord_all}
            excl_co = BAD.compute_congener_exclusions(
                excl_self,
                tsmi,
                ext_k2s,
                regime="tier3b",
                tau_cluster=C.TAU_CLUSTER,
                fp_cache=fp_cache,
            )
            surviving = [(int(pi), float(all_sims[int(pi)])) for pi in ord_all if pool_ik[int(pi)] not in excl_co]
            n_cl_ex = len(ord_all) - len(surviving)

        total_cluster_excluded += n_cl_ex
        chosen = surviving[:TOP_K]

        any_1step = False
        top1_rec = None
        for rank_k, (pi, sim) in enumerate(chosen):
            pik = pool_ik[pi]
            if pik in excl_co or pik in excl_self:
                cluster_leaks_verified += 1
                raise RuntimeError(f"Cluster-out leak detected for {row.molecule_id}: {pik}")
            pfk = int(pool_fk[pi])
            pc = rules.unpack_keys(np.array([pfk], dtype=np.uint64))[0]
            d_vec = tc.astype(np.int64) - pc.astype(np.int64)
            d_tup = tuple(int(x) for x in d_vec.tolist())
            in_1step = d_tup in curated_delta_set
            if in_1step:
                any_1step = True
            dmw = tmw - float(pool_mw[pi])
            rec = {
                "molecule_id": str(row.molecule_id),
                "dataset": str(row.dataset),
                "in_timstof_np_expanded": bool(row.in_timstof_np_expanded),
                "timstof_stratum_source": str(row.timstof_stratum_source),
                "live_B_hit": bool(row.live_B_hit),
                "live_B_cluster_out_hit": bool(row.live_B_cluster_out_hit),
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
            "in_timstof_np_expanded": bool(row.in_timstof_np_expanded),
            "timstof_stratum_source": str(row.timstof_stratum_source),
            "live_B_hit": bool(row.live_B_hit),
            "live_B_cluster_out_hit": bool(row.live_B_cluster_out_hit),
            "n_cluster_excluded": int(n_cl_ex),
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
    top5_pq = C.WORK_BUILD / "m1_bucket1_top5_parents.parquet"
    pq.write_table(pa.Table.from_pandas(top5_df, preserve_index=False), top5_pq)
    _log(f"Wrote {len(top5_df):,} cluster-out top-5 parent rows -> {top5_pq} (fallback_scans={n_fallback_scans})")

    mol_df = pd.DataFrame(per_mol_rows)

    slices: dict[str, Any] = {}
    for name, mask in (
        ("enveda_0_4_all", mol_df["dataset"] == "enveda_natural_products"),
        ("enveda_0_4_co_miss", (mol_df["dataset"] == "enveda_natural_products") & (~mol_df["live_B_cluster_out_hit"])),
        ("enveda_0_4_co_hit", (mol_df["dataset"] == "enveda_natural_products") & (mol_df["live_B_cluster_out_hit"])),
        ("timsbench_all", mol_df["dataset"] == "timsbench_plant_standards"),
        ("timsbench_co_miss", (mol_df["dataset"] == "timsbench_plant_standards") & (~mol_df["live_B_cluster_out_hit"])),
        ("public_np_all", mol_df["dataset"] == "public_natural_products"),
        ("public_np_co_miss", (mol_df["dataset"] == "public_natural_products") & (~mol_df["live_B_cluster_out_hit"])),
        ("np_0_4_all", mol_df["dataset"].isin(C.NP_DATASETS)),
        ("np_0_4_co_miss", mol_df["dataset"].isin(C.NP_DATASETS) & (~mol_df["live_B_cluster_out_hit"])),
        ("gnps_0_4_all", mol_df["dataset"] == "gnps_timstof_stress"),
        ("gnps_0_4_co_miss", (mol_df["dataset"] == "gnps_timstof_stress") & (~mol_df["live_B_cluster_out_hit"])),
        ("dev_0_4_all", np.ones(len(mol_df), dtype=bool)),
        ("dev_0_4_co_miss", ~mol_df["live_B_cluster_out_hit"]),
        ("timstof_np_expanded_all", mol_df["in_timstof_np_expanded"]),
        ("timstof_np_expanded_co_miss", mol_df["in_timstof_np_expanded"] & (~mol_df["live_B_cluster_out_hit"])),
        ("timstof_np_expanded_co_hit", mol_df["in_timstof_np_expanded"] & (mol_df["live_B_cluster_out_hit"])),
    ):
        slices[name] = summarize_slice(mol_df[mask])

    report = {
        "bucket": "m1_bucket1_parent_proximity_cluster_out",
        "regime": "tier3b_leave_congener_cluster_out",
        "tau_cluster": C.TAU_CLUSTER,
        "casmi_files_read": 0,
        "cluster_leaks": int(cluster_leaks_verified),
        "pool_stats": {
            "total_unique_ik14": int(len(pool_df)),
            "coconut_p59_unique_ik14": int(pool_df["in_coconut_p59"].sum()),
            "ref_lib_unique_ik14_e180_excl": int(pool_df["in_ref_lib"].sum()),
            "total_cluster_excluded_in_prefetch": int(total_cluster_excluded),
            "n_fallback_full_scans": int(n_fallback_scans),
        },
        "live_B_hit_counts": {
            "enveda_0_4_ao": int((mol_df["dataset"] == "enveda_natural_products").sum() and mol_df.loc[mol_df["dataset"] == "enveda_natural_products", "live_B_hit"].sum()),
            "enveda_0_4_co": int(mol_df.loc[mol_df["dataset"] == "enveda_natural_products", "live_B_cluster_out_hit"].sum()),
            "np_0_4_ao": int(mol_df.loc[mol_df["dataset"].isin(C.NP_DATASETS), "live_B_hit"].sum()),
            "np_0_4_co": int(mol_df.loc[mol_df["dataset"].isin(C.NP_DATASETS), "live_B_cluster_out_hit"].sum()),
            "timstof_np_expanded_ao": int(mol_df.loc[mol_df["in_timstof_np_expanded"], "live_B_hit"].sum()),
            "timstof_np_expanded_co": int(mol_df.loc[mol_df["in_timstof_np_expanded"], "live_B_cluster_out_hit"].sum()),
        },
        "slices": slices,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = C.RES_DIR / "m1_bucket1_parent_proximity.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    for k in ("enveda_0_4_co_miss", "np_0_4_co_miss", "timstof_np_expanded_all", "timstof_np_expanded_co_miss"):
        s = slices[k]
        _log(
            f"  {k}: n={s['n']}, close(T>=0.6,|dMW|<=180)={s['close_parent_exists_t60_mw180']} "
            f"({s['close_parent_rate_t60_mw180']*100:.1f}%), close(T>=0.5)={s['close_t50_mw180']} "
            f"({s['close_t50_rate_mw180']*100:.1f}%), med_T={s['median_top1_tanimoto']}, "
            f"1step_top1={s['in_curated_1step_delta_top1']}"
        )


if __name__ == "__main__":
    main()
