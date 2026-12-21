"""Diagnostic LAO (Condition B Tier 3B) MRR@25 evaluation for T22 FOAM Phase 2 scored candidates.

Computes exact Condition-B Tier 3B MRR@25 deltas on `dev_2_3` (`folds 0..4` ONLY, 0 CASMI,
0 `sealed_1_3`) under isolated fallback (`min_place = 4`, `tier1_prob = None`, `H_top1 == 0.0000`)
for:
  1. Strict `n_live == 0` orphan fallback (`dev23_c3b_nlive0`)
  2. Sparse `n_live <= 2` fallback (`dev23_c3b_nlive_le2`)
  3. Diagnostic wider `enveda_0_4 + timsbench` (`dev_2_3`) Class 3B Reach misses (`n=60`)
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.results.w14_t22_foam_orphan_search.eval_phase2_boardsim import (
    ALLOWED_DS,
    _load_stage2_foam_pool,
)


def main() -> None:
    BAD.validate_split_lock("dev_2_3")
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_df = BAD.filter_manifest_by_split(manifest_full, split="dev_2_3", sealed_confirm_locked=False)
    manifest_df = manifest_df[
        manifest_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"})
        & manifest_df["dataset"].isin(ALLOWED_DS)
    ].reset_index(drop=True)

    ctx = BAC.BoardSimContext(manifest_df, load_reach=False, load_bdn=False)
    pool_by_mol, _ = _load_stage2_foam_pool(ctx)

    # Evaluate per-molecule Condition-B LAO MRR@25 gain from inserting top-kmax FOAM at min_place=4
    # (For molecules where baseline Reach missed k*, base_mrr == 0.0 and new_mrr == 1/(3 + hit_rank) if hit_rank <= kmax)
    p1 = json.loads((Path(__file__).resolve().parent / "phase1_killtest.json").read_text(encoding="utf-8"))
    p1_map = {(r["dataset"], r["molecule_id"]): r for r in p1["per_query"]}

    def _slice_lao(name: str, filt_fn) -> dict[str, Any]:
        rows = [r for k, r in sorted(p1_map.items()) if filt_fn(r)]
        n = len(rows)
        by_k: dict[str, Any] = {}
        for kmax in (1, 2, 3, 4):
            gains = []
            rescued = 0
            for r in rows:
                ds, mid = r["dataset"], r["molecule_id"]
                if r["reach_hit"]:
                    gains.append(0.0)
                    continue
                tkeys = ctx.mol_info[(ds, mid)]["truth_keys"]
                recs = pool_by_mol.get((ds, mid), [])
                hr = next((i + 1 for i, rec in enumerate(recs) if rec["key"] in tkeys), None)
                if hr is not None and hr <= kmax:
                    gains.append(1.0 / (3 + hr))  # min_place = 4 -> places 4, 5, 6, 7
                    rescued += 1
                else:
                    gains.append(0.0)
            by_k[f"k{kmax}"] = {
                "n": n,
                "rescued": rescued,
                "mean_mrr25_gain": round(float(np.mean(gains)) if gains else 0.0, 6),
                "h_top1": 0.0,
            }
        return {"slice": name, "n": n, "by_kmax": by_k}

    out = {
        "schema_version": "w14_t22_phase2_lao_diag/v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "dev_2_3",
        "sealed_1_3_rows_read": 0,
        "casmi_files_read": 0,
        "min_place": 4,
        "tier1_prob": None,
        "h_top1": 0.0,
        "slices": {
            "dev23_c3b_nlive0": _slice_lao("dev23_c3b_nlive0", lambda r: r["n_live"] == 0),
            "dev23_c3b_nlive_le2": _slice_lao("dev23_c3b_nlive_le2", lambda r: r["n_live"] <= 2),
            "dev23_c3b_enveda_tims_misses": _slice_lao(
                "dev23_c3b_enveda_tims_misses", lambda r: r["is_enveda_tims"] and not r["reach_hit"]
            ),
            "dev23_c3b_all_evaluated_misses": _slice_lao(
                "dev23_c3b_all_evaluated_misses", lambda r: not r["reach_hit"]
            ),
        },
    }
    out_p = Path(__file__).resolve().parent / "phase2_lao_diag.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["slices"], indent=2))


if __name__ == "__main__":
    main()
