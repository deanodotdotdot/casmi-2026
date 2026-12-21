"""Live Fix 3 formula stage check (ppm=15.0, timstof_ppm_offset=1.45, window5_prior_ppm, top_high_mw=250) on Enveda & TIMS Bench (folds 0-4)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import catalog
from pipeline.formula import stage as f_stage
from pipeline.formula_rank import stage as fr_stage
from pipeline.formula_to_isomer import stage as f2i_stage
from pipeline.paths import INPUTS, OUT


def main() -> None:
    EVAL_RUNS = INPUTS / "evaluation_runs"
    INDEX = INPUTS / "formula_to_isomer" / "index"
    SETRANK_DEV = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
    meta = pq.read_table(SETRANK_DEV / "meta.parquet").to_pandas()
    out_root = OUT / "forensic_0cu" / "fix3_live_formula"
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        t0 = time.time()
        spec_dir = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra"
        pop = catalog.population(ds)
        ans = catalog.answers(ds)
        id_col = "molecule_id" if "molecule_id" in ans.columns else ("case_id" if "case_id" in ans.columns else ans.columns[0])
        pid_col = "molecule_id" if "molecule_id" in pop.columns else ("case_id" if "case_id" in pop.columns else pop.columns[0])
        kcol = "key" if "key" in ans.columns else ("metric_key" if "metric_key" in ans.columns else [c for c in ans.columns if "key" in c][0])
        ans_key = dict(zip(ans[id_col], ans[kcol]))
        fold_map = dict(zip(pop[pid_col], pop["fold"].astype(str)))
        mids_04 = sorted(m for m, f in fold_map.items() if f != "external_check" and m in ans_key)
        unseen_04 = set(meta.loc[(meta["dataset"] == ds) & (meta["fold"].astype(str) != "external_check"), "molecule_id"].tolist())

        d_fix3 = out_root / ds
        if not (d_fix3 / "formula_to_isomer" / "record.json").is_file():
            f_stage.run(spec_dir, d_fix3 / "formula", ppm=15.0, timstof_ppm_offset=1.45, processes=8, log=lambda *a: None)
            fr_stage.run(d_fix3 / "formula", spec_dir, d_fix3 / "formula_rank", restrict_to=INDEX / "formula_keys.npy",
                         formula_rank_mode="window5_prior_ppm", processes=8, log=lambda *a: None)
            f2i_stage.run(d_fix3 / "formula_rank", d_fix3 / "formula_to_isomer", index=INDEX, top_high_mw=250, log=lambda *a: None)

        c_leg = pq.read_table(EVAL_RUNS / ds / "up_to_3_spectra" / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "formula_rank"]).to_pandas()
        c_f3 = pq.read_table(d_fix3 / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "formula_rank"]).to_pandas()

        def _stats(cdf, mol_set):
            sub = cdf[cdf["molecule_id"].isin(mol_set)]
            by_m = sub.groupby("molecule_id")["key"].agg(set).to_dict()
            ans_hit = [ans_key[m] in by_m.get(m, set()) for m in mol_set]
            sub_ans = sub[sub["key"] == sub["molecule_id"].map(ans_key)]
            f_rank_map = dict(zip(sub_ans["molecule_id"], sub_ans["formula_rank"]))
            top1_f = [f_rank_map.get(m, 999) == 1 for m in mol_set]
            cands_per_m = [len(by_m.get(m, set())) for m in mol_set]
            return {
                "n_mol": len(mol_set),
                "gate3_recall": round(float(np.mean(ans_hit)), 4),
                "n_in_cands": int(sum(ans_hit)),
                "top1_formula_recall": round(float(np.mean(top1_f)), 4),
                "n_top1_formula": int(sum(top1_f)),
                "mean_cands": round(float(np.mean(cands_per_m)), 1),
                "median_cands": round(float(np.median(cands_per_m)), 1),
            }

        s_leg_all = _stats(c_leg, mids_04)
        s_f3_all = _stats(c_f3, mids_04)
        s_leg_uns = _stats(c_leg, sorted(unseen_04))
        s_f3_uns = _stats(c_f3, sorted(unseen_04))
        summary[ds] = {"all_0_4_legacy": s_leg_all, "all_0_4_fix3": s_f3_all, "unseen_0_4_legacy": s_leg_uns, "unseen_0_4_fix3": s_f3_uns, "seconds": round(time.time() - t0, 1)}
        print(f"[Fix3 Live {ds}] all_0_4: Gate3 {s_leg_all['n_in_cands']}/{s_leg_all['n_mol']} ({s_leg_all['gate3_recall']:.4f}) -> {s_f3_all['n_in_cands']}/{s_f3_all['n_mol']} ({s_f3_all['gate3_recall']:.4f}) "
              f"| Top1-formula {s_leg_all['n_top1_formula']} -> {s_f3_all['n_top1_formula']} "
              f"| mean_cands {s_leg_all['mean_cands']} -> {s_f3_all['mean_cands']} ({summary[ds]['seconds']}s)")

    (out_root / "live_formula_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
