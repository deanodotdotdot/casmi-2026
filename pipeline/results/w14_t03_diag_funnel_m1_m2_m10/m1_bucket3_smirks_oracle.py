"""W14 T03 M1 Bucket 3 — Cluster-Out 2-Hop & Expanded Biosynthetic SMIRKS Oracle.

Adapts PG-06 Bucket 3 to strict Tier 3B Leave-Congener-Cluster-Out (`tau_cluster=0.72` Morgan-2048)
starting from the top-5 surviving cluster-out parents (from `m1_bucket1_top5_parents.parquet`),
evaluating across `enveda_0_4`, `timsbench`, `public_np`, `np_0_4`, AND the 1,701-molecule
`timstof_np_expanded` primary pool.

Explicitly reports Round 6 Kill Gate (a) (`#70` / `T20`):
  Does 2-step generation reach >= +5% more cluster-out answers than 1-step?

Outputs:
  - `pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m1_bucket3_smirks_oracle.json`
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from multiprocessing import get_context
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

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pyarrow.parquet as pq
from rdkit import RDLogger

from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.results.pregate_pg06_reach_funnel_oracle import bucket3_smirks_oracle as PG3
from pipeline.results.w14_t03_diag_funnel_m1_m2_m10 import m1_common as C

RDLogger.DisableLog("rdApp.*")

N_WORKERS = 4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _gate_t20_stats(s_dict: dict[str, Any]) -> dict[str, Any]:
    """Compute Round 6 Kill Gate (a) (#70 / T20): 2-step vs 1-step lift."""
    c1 = s_dict["curated_1hop"]
    c2 = s_dict["curated_2hop"]
    e1 = s_dict["expanded_1hop"]
    e2 = s_dict["expanded_2hop"]
    n = int(c1["n_targets"])
    if n == 0:
        return {"n_targets": 0}
    c_delta_hits = int(c2["ik14_hits"] - c1["ik14_hits"])
    c_rel_lift = (c_delta_hits / c1["ik14_hits"]) if c1["ik14_hits"] > 0 else (1.0 if c_delta_hits > 0 else 0.0)
    c_abs_pp = (c2["ik14_hits"] - c1["ik14_hits"]) / n

    e_delta_hits = int(e2["ik14_hits"] - e1["ik14_hits"])
    e_rel_lift = (e_delta_hits / e1["ik14_hits"]) if e1["ik14_hits"] > 0 else (1.0 if e_delta_hits > 0 else 0.0)
    e_abs_pp = (e2["ik14_hits"] - e1["ik14_hits"]) / n

    return {
        "n_targets": n,
        "curated_1hop_hits": int(c1["ik14_hits"]),
        "curated_2hop_hits": int(c2["ik14_hits"]),
        "curated_delta_hits": c_delta_hits,
        "curated_rel_lift_pct": round(c_rel_lift * 100.0, 2),
        "curated_abs_lift_pp": round(c_abs_pp * 100.0, 2),
        "curated_branching_ratio": round(
            c2["mean_branching_per_target"] / max(c1["mean_branching_per_target"], 1e-6), 2
        ),
        "expanded_1hop_hits": int(e1["ik14_hits"]),
        "expanded_2hop_hits": int(e2["ik14_hits"]),
        "expanded_delta_hits": e_delta_hits,
        "expanded_rel_lift_pct": round(e_rel_lift * 100.0, 2),
        "expanded_abs_lift_pp": round(e_abs_pp * 100.0, 2),
        "expanded_branching_ratio": round(
            e2["mean_branching_per_target"] / max(e1["mean_branching_per_target"], 1e-6), 2
        ),
        "passes_ge_5pct_rel_curated": bool(c_rel_lift >= 0.05),
        "passes_ge_5pp_abs_curated": bool(c_abs_pp >= 0.05),
        "passes_ge_5pct_rel_expanded": bool(e_rel_lift >= 0.05),
        "passes_ge_5pp_abs_expanded": bool(e_abs_pp >= 0.05),
    }


def main() -> None:
    t0 = time.time()
    _log("=== W14 T03 M1 Bucket 3: Cluster-Out 2-Hop & Expanded SMIRKS Oracle ===")

    top5_pq = C.WORK_BUILD / "m1_bucket1_top5_parents.parquet"
    targets_pq = C.WORK_BUILD / "m1_targets_cluster_out.parquet"
    if not top5_pq.is_file() or not targets_pq.is_file():
        raise FileNotFoundError("Run m1_bucket1_parent_proximity.py first.")
    top5_df = pq.read_table(top5_pq).to_pandas()
    targets = pq.read_table(targets_pq).to_pandas()

    # Evaluate all cluster-out missed targets in NP_DATASETS U timstof_np_expanded
    eval_mask = (targets["dataset"].isin(C.NP_DATASETS) | targets["in_timstof_np_expanded"].astype(bool)) & (
        ~targets["live_B_cluster_out_hit"].astype(bool)
    )
    missed = targets[eval_mask].copy().reset_index(drop=True)
    _log(
        f"Evaluating {len(missed):,} cluster-out missed targets in NP04 U timstof_np_expanded "
        f"(enveda={(missed['dataset']=='enveda_natural_products').sum()}, "
        f"timsbench={(missed['dataset']=='timsbench_plant_standards').sum()}, "
        f"public_np={(missed['dataset']=='public_natural_products').sum()}, "
        f"timstof_np_expanded={missed['in_timstof_np_expanded'].sum()})"
    )

    miss_ids = set(missed["molecule_id"].astype(str).tolist())
    p_by_mol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in top5_df[top5_df["molecule_id"].isin(miss_ids)].sort_values("rank_k").itertuples(index=False):
        pc = rules.unpack_keys(np.array([int(r.parent_formula_key)], dtype=np.uint64))[0]
        p_by_mol[str(r.molecule_id)].append({
            "parent_ik14": str(r.parent_ik14),
            "parent_smiles": str(r.parent_smiles),
            "parent_counts": pc.tolist(),
            "tanimoto": float(r.tanimoto),
        })

    in_ts_map = dict(zip(missed["molecule_id"].astype(str), missed["in_timstof_np_expanded"].astype(bool)))

    tasks: list[dict[str, Any]] = []
    for r in missed.itertuples(index=False):
        mid = str(r.molecule_id)
        tc = rules.unpack_keys(np.array([int(r.formula_key)], dtype=np.uint64))[0]
        tasks.append({
            "molecule_id": mid,
            "dataset": str(r.dataset),
            "target_counts": tc.tolist(),
            "truth_ik14s": sorted(set(str(r.truth_ik14_csv).split(","))),
            "parents": p_by_mol.get(mid, [])[:5],
        })

    _log(f"Running cluster-out SMIRKS oracle across {len(tasks)} targets on {N_WORKERS} CPU workers...")
    ctx = get_context("spawn")
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx, initializer=mp_worker_initializer) as ex:
        for idx_r, res in enumerate(ex.map(PG3._eval_one_target_worker, tasks, chunksize=4), start=1):
            res["in_timstof_np_expanded"] = bool(in_ts_map.get(res["molecule_id"], False))
            results.append(res)
            if idx_r % 200 == 0 or idx_r == len(tasks):
                _log(f"  progress: {idx_r}/{len(tasks)} targets ({time.time() - t0:.1f}s)")

    slices: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for sname, pred in (
        ("enveda_0_4_co_misses", lambda x: x["dataset"] == "enveda_natural_products"),
        ("timsbench_co_misses", lambda x: x["dataset"] == "timsbench_plant_standards"),
        ("public_np_co_misses", lambda x: x["dataset"] == "public_natural_products"),
        ("np_0_4_co_misses", lambda x: x["dataset"] in C.NP_DATASETS),
        ("np_0_4_co_misses_close_t60", lambda x: (x["dataset"] in C.NP_DATASETS) and x["top1_tanimoto"] >= 0.60),
        ("timstof_np_expanded_co_misses", lambda x: x["in_timstof_np_expanded"]),
        ("timstof_np_expanded_co_misses_close_t60", lambda x: x["in_timstof_np_expanded"] and x["top1_tanimoto"] >= 0.60),
        ("timstof_np_expanded_co_misses_close_t50", lambda x: x["in_timstof_np_expanded"] and x["top1_tanimoto"] >= 0.50),
    ):
        sub = [x for x in results if pred(x)]
        slices[sname] = {
            reg: PG3._summarize_regime(sub, reg)
            for reg in ("curated_1hop", "curated_2hop", "expanded_1hop", "expanded_2hop")
        }
        gates[sname] = _gate_t20_stats(slices[sname])

    report = {
        "bucket": "m1_bucket3_smirks_oracle_cluster_out",
        "regime": "tier3b_leave_congener_cluster_out",
        "tau_cluster": C.TAU_CLUSTER,
        "casmi_files_read": 0,
        "n_curated_reactions": len(VNG.CURATED_REACTIONS),
        "n_expanded_added_reactions": len(PG3.EXPANDED_BIOSYNTHETIC_REACTIONS),
        "n_total_expanded_reactions": len(PG3.ALL_EXPANDED_REACTIONS),
        "slices": slices,
        "gate_t20_2step_vs_1step": gates,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = C.RES_DIR / "m1_bucket3_smirks_oracle.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    for sname in ("enveda_0_4_co_misses", "np_0_4_co_misses", "timstof_np_expanded_co_misses"):
        g = gates[sname]
        _log(
            f"  [{sname}] n={g['n_targets']} | curated 1h->2h: {g['curated_1hop_hits']}->{g['curated_2hop_hits']} "
            f"(+{g['curated_delta_hits']}, rel={g['curated_rel_lift_pct']:+.1f}%, abs={g['curated_abs_lift_pp']:+.2f}pp, "
            f"branch={g['curated_branching_ratio']}x) | expanded 1h->2h: {g['expanded_1hop_hits']}->{g['expanded_2hop_hits']} "
            f"(+{g['expanded_delta_hits']}, rel={g['expanded_rel_lift_pct']:+.1f}%, abs={g['expanded_abs_lift_pp']:+.2f}pp)"
        )


if __name__ == "__main__":
    main()
