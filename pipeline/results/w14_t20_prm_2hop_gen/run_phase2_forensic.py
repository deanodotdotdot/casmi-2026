"""Wave 14-3 T20 Phase 2 Molecule-Level Forensic Audit on full `dev_2_3 Class 3B` (N=1,175, 0 CU, 0 sealed_1_3).

Quantifies exact molecule-level wins/losses (`all_routed` vs `isolated_nlive_lt2`) on all 1,175 `dev_2_3`
molecules under `strict_tier3b=True` (`0.492` stack) to diagnose why Phase 1's `+23/-0` Top-10 IK14 recall
gain did not survive Stage-2 specialist admission (`+7/-13` overall, `+0/-2` on Enveda+TIMS, `+0/-0` isolated).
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
from pipeline.results.w14_t20_prm_2hop_gen import run_phase2_eval as P2

OUT_DIR = ROOT / "pipeline" / "results" / "w14_t20_prm_2hop_gen"


def main() -> None:
    t0 = time.perf_counter()
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    ctx = BAC.BoardSimContext(manifest_df, load_bdn=False, load_reach=True, log=lambda *_: None)
    spec = BAC.profile_spec_from_json(P2.BASE_PROFILE)
    t20_by_pair, _ = P2._load_t20_scored_novels(ctx)

    dev_manifest = BAD.filter_manifest_by_split(manifest_df, split="dev_2_3")
    prim = dev_manifest[dev_manifest["in_primary_pool"]].copy()
    all_pairs = sorted((str(r.dataset), str(r.molecule_id)) for r in prim.itertuples(index=False))
    et_mask = np.array([d in ("enveda_natural_products", "timsbench_plant_standards") for d, _ in all_pairs], dtype=bool)
    mkeys = [f"{d}:{m}" for d, m in all_pairs]

    b_3b = pd.DataFrame(
        {
            "dataset": [d for d, _ in all_pairs],
            "molecule_id": [m for _, m in all_pairs],
            "stratum": ["Class3B_cluster"] * len(all_pairs),
        }
    )
    base_3b = BAC.evaluate_board(ctx, b_3b, spec)

    # Mode 1: all_routed
    on, oraw = P2._inject_t20_into_ctx(ctx, t20_by_pair)
    cand_all = BAC.evaluate_board(ctx, b_3b, spec)
    P2._restore_ctx(ctx, on, oraw)

    # Mode 2: isolated_nlive_lt2 (only inject where n_live < 2, never displacing strong live pools)
    t20_nl2 = {
        p: rows
        for p, rows in t20_by_pair.items()
        if len(ctx.reach_novels.get((p[0], "noref_B", p[1]), ())) < 2
    }
    on, oraw = P2._inject_t20_into_ctx(ctx, t20_nl2)
    cand_nl2 = BAC.evaluate_board(ctx, b_3b, spec)
    P2._restore_ctx(ctx, on, oraw)

    def _summarize(res: dict[str, Any]) -> dict[str, Any]:
        diff = res["mrr"] - base_3b["mrr"]
        bs_all = BAC.molecule_cluster_paired_bootstrap(res["mrr"], base_3b["mrr"], mkeys, n_boot=10000)
        bs_et = BAC.molecule_cluster_paired_bootstrap(
            res["mrr"][et_mask], base_3b["mrr"][et_mask], [m for m, f in zip(mkeys, et_mask) if f], n_boot=10000
        )
        changed = []
        for i in np.flatnonzero(np.abs(diff) > 1e-12):
            d, m = all_pairs[int(i)]
            changed.append(
                {
                    "dataset": d,
                    "molecule_id": m,
                    "n_live": len(ctx.reach_novels.get((d, "noref_B", m), ())),
                    "base_mrr": round(float(base_3b["mrr"][i]), 6),
                    "cand_mrr": round(float(res["mrr"][i]), 6),
                    "delta_mrr": round(float(diff[i]), 6),
                }
            )
        return {
            "all_dev_2_3_class3b": {
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in bs_all.items()},
                "n_wins": int((diff > 1e-9).sum()),
                "n_losses": int((diff < -1e-9).sum()),
            },
            "enveda_timsbench_dev_2_3_class3b": {
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in bs_et.items()},
                "n_wins": int((diff[et_mask] > 1e-9).sum()),
                "n_losses": int((diff[et_mask] < -1e-9).sum()),
            },
            "changed_molecules": changed,
        }

    out = {
        "task": "w14_t20_prm_2hop_gen",
        "phase": "phase2_forensic_dev_2_3",
        "base_profile": P2.BASE_PROFILE,
        "invariants": {"casmi_files_read": 0, "sealed_1_3_evaluated": 0, "n_dev_2_3_mols": len(all_pairs)},
        "all_routed": _summarize(cand_all),
        "isolated_nlive_lt2": _summarize(cand_nl2),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    out_p = OUT_DIR / "phase2_forensic_dev_2_3.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p} in {out['wall_seconds']}s")


if __name__ == "__main__":
    main()
