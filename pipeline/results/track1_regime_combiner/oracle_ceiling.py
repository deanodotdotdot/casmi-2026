"""In-sample 4-channel simplex oracle ceiling check on NP04 (nolib, shortlist, 0% shrinkage)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.results.track1_regime_combiner import regime_combiner as RC

OUT_PATH = Path(__file__).resolve().parent / "oracle_ceiling.json"


def main() -> int:
    bundle = RC.load_cube_bundle()
    data = RC._extract_np_shortlist_data(bundle, "polarity")
    mols_df = bundle["molecules"]
    np_mask = mols_df["dataset"].isin(DC.NP_DATASETS) & (mols_df["fold"].astype(str) != "external_check")
    np_mols = mols_df.loc[np_mask].reset_index(drop=True)
    gt_elem = DC.molecule_element_classes(np_mols)
    cho_m = gt_elem == "CHO"
    chno_m = gt_elem == "CHNO"
    env_m = (np_mols["dataset"] == "enveda_natural_products").to_numpy()
    tims_m = (np_mols["dataset"] == "timsbench_plant_standards").to_numpy()
    pol = np_mols["polarity"].astype(str).to_numpy()

    cv2_cfg, _ = RC.scv2.load_config(J.DEFAULT_COMBINER_V2)
    m = data["mol_short"]
    n_mol = data["n_mol"]
    ch_list = ["ranker", "glacier", "flare_v1", "flare_v2"]
    ch_vals = dict(data["ch_vals"])
    ch_vals["glacier"] = RC.scv2.prepare_glacier_with_backfill(
        ch_vals["glacier"],
        ch_vals["iceberg"],
        backfill=True,
        backfill_scale=cv2_cfg["iceberg_backfill_scale"],
    )
    z_mat = np.zeros((len(m), 4), dtype=np.float64)
    for i, ch in enumerate(ch_list):
        filled, _ = RC.scv2.fill_channel_within_mol_min(ch_vals[ch], m, n_mol)
        z_mat[:, i] = filled / float(cv2_cfg["channel_scales"][ch])

    base_sub = bundle["base"]
    np_mids = np_mols["molecule_id"].astype(str).tolist()
    mp = {mid: i for i, mid in enumerate(np_mids)}
    row_mask = base_sub["molecule_id"].astype(str).isin(mp).to_numpy() & base_sub["in_shortlist"].to_numpy(bool)
    sub_sl = base_sub.iloc[np.flatnonzero(row_mask)]
    frank = sub_sl["formula_rank"].to_numpy(np.int64)
    is_ans = data["is_ans"]
    frozen_pf = data["frozen_pf"]
    wave_d_sp = data["wave_d_sp"]
    target_std = RC.scv2.mean_within_mol_std(wave_d_sp, m, n_mol)

    _, rr_base = J._eval_mrr_fast(m, n_mol, frozen_pf + wave_d_sp, frank, is_ans)

    grid = []
    for i in range(0, 21):
        for j in range(0, 21 - i):
            for k in range(0, 21 - i - j):
                l = 20 - i - j - k
                grid.append((i / 20.0, j / 20.0, k / 20.0, l / 20.0))
    grid_arr = np.asarray(grid, dtype=np.float64)

    best_global_np: dict[str, object] = {"diff_np_0_4": -1.0}
    best_global_cho: dict[str, object] = {"diff_np_cho": -1.0}
    best_per_pol_cho: dict[str, dict[str, object]] = {p: {"diff_cho": -1.0} for p in ("pos_only", "neg_only", "both", "other")}

    for w in grid_arr:
        raw = z_mat @ w
        std = RC.scv2.mean_within_mol_std(raw, m, n_mol)
        if not np.isfinite(std) or std <= 1e-12:
            continue
        sp = raw * (target_std / std)
        _, rr = J._eval_mrr_fast(m, n_mol, frozen_pf + sp, frank, is_ans)
        d_np = float(rr.mean() - rr_base.mean())
        d_cho = float(rr[cho_m].mean() - rr_base[cho_m].mean())
        if d_np > float(best_global_np["diff_np_0_4"]):
            best_global_np = {
                "weights": dict(zip(ch_list, [round(float(x), 4) for x in w])),
                "diff_np_0_4": round(d_np, 6),
                "diff_np_cho": round(d_cho, 6),
                "diff_np_chno": round(float(rr[chno_m].mean() - rr_base[chno_m].mean()), 6),
                "diff_enveda_0_4": round(float(rr[env_m].mean() - rr_base[env_m].mean()), 6),
                "diff_timsbench": round(float(rr[tims_m].mean() - rr_base[tims_m].mean()), 6),
            }
        if d_cho > float(best_global_cho["diff_np_cho"]):
            best_global_cho = {
                "weights": dict(zip(ch_list, [round(float(x), 4) for x in w])),
                "diff_np_0_4": round(d_np, 6),
                "diff_np_cho": round(d_cho, 6),
                "diff_np_chno": round(float(rr[chno_m].mean() - rr_base[chno_m].mean()), 6),
                "diff_enveda_0_4": round(float(rr[env_m].mean() - rr_base[env_m].mean()), 6),
                "diff_timsbench": round(float(rr[tims_m].mean() - rr_base[tims_m].mean()), 6),
            }
        for p in best_per_pol_cho:
            pm = (pol == p) & cho_m
            if pm.any():
                dp = float(rr[pm].mean() - rr_base[pm].mean())
                if dp > float(best_per_pol_cho[p]["diff_cho"]):
                    best_per_pol_cho[p] = {
                        "n_cho": int(pm.sum()),
                        "diff_cho": round(dp, 6),
                        "weights": dict(zip(ch_list, [round(float(x), 4) for x in w])),
                    }

    oracle_pol_cho = sum(
        float(best_per_pol_cho[p]["diff_cho"]) * int(best_per_pol_cho[p]["n_cho"])
        for p in best_per_pol_cho
    ) / int(cho_m.sum())

    out = {
        "grid_points": int(len(grid_arr)),
        "step": 0.05,
        "mode": "nolib_shortlist_in_sample_upper_bound",
        "baseline": {
            "np_0_4": round(float(rr_base.mean()), 6),
            "np_cho": round(float(rr_base[cho_m].mean()), 6),
            "np_chno": round(float(rr_base[chno_m].mean()), 6),
            "enveda_0_4": round(float(rr_base[env_m].mean()), 6),
            "timsbench": round(float(rr_base[tims_m].mean()), 6),
        },
        "best_global_np_0_4": best_global_np,
        "best_global_np_cho": best_global_cho,
        "in_sample_per_polarity_cho_ceiling": round(float(oracle_pol_cho), 6),
        "per_polarity_cho_oracle": best_per_pol_cho,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
