"""5-fold OOF weight sweep (w_isdb >= 0, 0% shrinkage, frozen priors) on dev04_cube.

Finds OOF weights on folds 0..4 for `isdb_hybrid_centered`, `isdb_hybrid_z`,
`isdb_maxe_centered`, `isdb_slope_centered`, and `covered_only_swap`, optimizing
`np_cho` (and checking `np_0_4`) on the 4 training folds of each split, then writes
OOF weight maps for official `judge.py cube --tier dev04` evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.results.track3_w10e_isdb_known_order import isdb_hook


def _base_t1a_v2_t1c_spec() -> dict[str, Any]:
    spec = judge.preset_arrangement("wave_d_s4_t1a")
    spec["light_lib_cutoff"] = 0.80
    spec["name"] = "wave_d_s4_t1a_v2_t1c"
    return spec


def _eval_fold_mrrs(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    cdir: Path,
    spec: dict[str, Any],
    scores_path: Path,
    col: str,
    w: float,
    mode: str = "additive",
    slope_w: float = 0.0,
) -> pd.DataFrame:
    sp = dict(spec)
    sp["hook_scores_parquet"] = str(scores_path)
    sp["hook_col"] = col
    sp["hook_w"] = float(w)
    sp["hook_mode"] = mode
    sp["hook_slope_w"] = float(slope_w)
    return judge.score_arrangement_on_cube(
        molecules,
        base,
        channels,
        sp,
        tier="dev04",
        modes=("noref",),
        hook=isdb_hook.apply_isdb_hook,
        cube_dir=cdir,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-parquet", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    cdir = DC.resolve_cube_dir(None)
    _, molecules, base, channels = DC.load_cube(
        cdir,
        channels=("ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"),
    )
    base_spec = _base_t1a_v2_t1c_spec()

    mols = molecules.copy()
    mols["element_class"] = DC.molecule_element_classes(mols)
    is_dev04 = mols["is_dev04"].to_numpy(bool)
    is_np = is_dev04 & mols["dataset"].isin(["enveda_natural_products", "public_natural_products"]).to_numpy(bool)
    is_np_cho = is_np & (mols["element_class"].to_numpy() == "CHO")
    folds = mols["fold"].astype(str).to_numpy()

    grid_centered = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    grid_z = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 1.0]

    configs = [
        ("isdb_hybrid_centered_add", "isdb_hybrid_centered", "additive", grid_centered),
        ("isdb_hybrid_z_add", "isdb_hybrid_z", "additive", grid_z),
        ("isdb_hybrid_centered_swap", "isdb_hybrid_centered", "covered_only_swap", grid_centered),
        ("isdb_maxe_centered_add", "isdb_maxe_centered", "additive", grid_centered),
        ("isdb_slope_centered_add", "isdb_slope_centered", "additive", grid_centered),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"elapsed_s": 0.0, "configs": {}}

    # Baseline per-mol MRR (align to molecules order)
    mid_order = mols["molecule_id"].astype(str).to_numpy()
    base_pm = _eval_fold_mrrs(molecules, base, channels, cdir, base_spec, args.scores_parquet, "isdb_hybrid_centered", 0.0, "additive")
    if "molecule_id" in base_pm.columns:
        base_pm = base_pm.set_index("molecule_id")
    base_mrr = base_pm.reindex(mid_order)["rr_noref"].fillna(0.0).to_numpy(np.float64)

    for cname, col, mode, grid in configs:
        mrr_by_w: dict[float, np.ndarray] = {}
        grid_table = []
        for w in grid:
            pm = _eval_fold_mrrs(molecules, base, channels, cdir, base_spec, args.scores_parquet, col, w, mode)
            if "molecule_id" in pm.columns:
                pm = pm.set_index("molecule_id")
            arr = pm.reindex(mid_order)["rr_noref"].fillna(0.0).to_numpy(np.float64)
            mrr_by_w[w] = arr
            grid_table.append(
                {
                    "w": w,
                    "d_np_cho": round(float((arr - base_mrr)[is_np_cho].mean()), 5),
                    "d_np_0_4": round(float((arr - base_mrr)[is_np].mean()), 5),
                }
            )

        # 5-fold OOF selection optimizing np_cho on the 4 training folds
        oof_weights: dict[str, float] = {}
        oof_mrr = np.zeros_like(base_mrr)
        for f in ("0", "1", "2", "3", "4"):
            tr_mask = (folds != f) & is_np_cho
            te_mask = folds == f
            best_w = max(grid, key=lambda w: float(mrr_by_w[w][tr_mask].mean()))
            oof_weights[f] = best_w
            oof_mrr[te_mask] = mrr_by_w[best_w][te_mask]

        oof_path = args.out_dir / f"oof_weights_{cname}.json"
        oof_path.write_text(json.dumps(oof_weights, indent=2) + "\n", encoding="utf-8")

        summary["configs"][cname] = {
            "col": col,
            "mode": mode,
            "oof_weights": oof_weights,
            "oof_d_np_cho": round(float((oof_mrr - base_mrr)[is_np_cho].mean()), 5),
            "oof_d_np_0_4": round(float((oof_mrr - base_mrr)[is_np].mean()), 5),
            "grid": grid_table,
        }
        print(
            f"[{cname:28s}] OOF weights={oof_weights} | OOF d_np_cho={summary['configs'][cname]['oof_d_np_cho']:+.5f} "
            f"| OOF d_np_0_4={summary['configs'][cname]['oof_d_np_0_4']:+.5f}",
            flush=True,
        )

    summary["elapsed_s"] = round(time.time() - t0, 2)
    (args.out_dir / "oof_sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OOF Sweep] Done in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
