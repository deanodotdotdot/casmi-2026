"""Gate #4 score-scale check, per-adduct/dataset breakdown on all 38 `no_g2` dev04
molecules, calibrated 50/50 blend comparison, and official `judge.py cube --tier dev04`
evaluation (pure swap & calibrated 50/50 blend vs `wave_d_s4_t1a` and `t1a_v2`).

Zero CASMI reads. Zero writes to main/build/.

Usage:
  SWARM_MAX_CORES=4 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
    pipeline/results/track3_w11_multiplex_iceberg/run_judge_eval.py
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MAIN_ROOT = Path("/home/dean/mass-spec")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(threads=1)

import numpy as np
import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J

EVAL_DIR = ROOT / "build/w11_multiplex_iceberg/eval_dev04"
RESULTS_DIR = ROOT / "pipeline/results/track3_w11_multiplex_iceberg"


def _mrr25_for_col(
    df_sub: pd.DataFrame, score_col: str, truth: dict[str, set[str]]
) -> tuple[float, dict[str, float]]:
    per_mol: dict[str, float] = {}
    for mid, g in df_sub.groupby("molecule_id", sort=False):
        tkeys = truth.get(str(mid), set())
        if not tkeys:
            continue
        vals = g[score_col].to_numpy(dtype=np.float64)
        ord_idx = np.argsort(-np.where(np.isfinite(vals), vals, -1e9), kind="mergesort")
        top_keys = g["key"].iloc[ord_idx[:25]].tolist()
        rr = 0.0
        for rk, k in enumerate(top_keys, start=1):
            if k in tkeys:
                rr = 1.0 / rk
                break
        per_mol[str(mid)] = rr
    mean_rr = float(np.mean(list(per_mol.values()))) if per_mol else 0.0
    return mean_rr, per_mol


def _zscore_calibrated_blend(
    base_vals: np.ndarray,
    new_vals: np.ndarray,
    mol_ids: np.ndarray,
    mask: np.ndarray,
    w_new: float = 0.5,
) -> np.ndarray:
    """Gate #4 per-molecule z-score calibrated blend rescaled to baseline mean/std."""
    out = base_vals.copy()
    sub_idx = np.flatnonzero(mask)
    by_m: dict[str, list[int]] = {}
    for i in sub_idx.tolist():
        by_m.setdefault(str(mol_ids[i]), []).append(i)
    for idxs in by_m.values():
        arr_i = np.asarray(idxs, dtype=np.int64)
        b = base_vals[arr_i]
        n = new_vals[arr_i]
        fin = np.isfinite(b) & np.isfinite(n)
        if int(fin.sum()) < 2:
            out[arr_i] = np.where(np.isfinite(n), n, b)
            continue
        bm, bs = float(np.mean(b[fin])), float(np.std(b[fin]))
        nm, ns = float(np.mean(n[fin])), float(np.std(n[fin]))
        if bs < 1e-12 or ns < 1e-12:
            out[arr_i] = (1.0 - w_new) * b + w_new * n
            continue
        zb = (b - bm) / bs
        zn = (n - nm) / ns
        z_blend = (1.0 - w_new) * zb + w_new * zn
        # Rescale back to baseline mean/std so combiner scale stays calibrated
        z_std = float(np.std(z_blend[fin]))
        if z_std > 1e-12:
            z_blend = z_blend * (bs / z_std) + bm
        else:
            z_blend = z_blend * bs + bm
        out[arr_i] = np.where(fin, z_blend, np.where(np.isfinite(n), n, b))
    return out


def run_judge_with_channel(
    cdir: Path,
    meta: dict[str, Any],
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels_orig: dict[str, pd.DataFrame],
    new_ic_df: pd.DataFrame,
    *,
    baseline_name: str,
    spec_overrides: dict[str, Any] | None = None,
    out_json: Path,
    boot: int = 10000,
) -> dict[str, Any]:
    """Run official `judge.score_arrangement_on_cube` + `compare_per_molecule` + `decide_verdict`."""
    spec = J.preset_arrangement(baseline_name, cube_dir=cdir)
    if spec_overrides:
        spec.update(spec_overrides)
    ch_var = dict(channels_orig)
    ch_var["iceberg_backfill"] = new_ic_df

    base_pm = J.score_arrangement_on_cube(
        molecules, base, channels_orig, spec, tier="dev04", modes=("noref", "twins", "nolib"), cube_dir=cdir
    )
    var_pm = J.score_arrangement_on_cube(
        molecules, base, ch_var, spec, tier="dev04", modes=("noref", "twins", "nolib"), cube_dir=cdir
    )
    report = J.compare_per_molecule(
        molecules, base_pm, var_pm, tier="dev04", modes=("noref", "twins", "nolib"), n_boot=boot
    )
    verdict, reasons = J.decide_verdict(report, tier="dev04", require_twins=True)
    payload = {
        "schema": "w11_multiplex_iceberg_judge_cube/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline": baseline_name,
        "spec_overrides": spec_overrides or {},
        "tier": "dev04",
        "boot": boot,
        "verdict": verdict,
        "reasons": reasons,
        "report": report,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    cdir = DC.resolve_cube_dir()
    meta, molecules, base, channels = DC.load_cube(
        cdir,
        channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"],
    )
    w11_ch_path = EVAL_DIR / "iceberg_backfill_w11.parquet"
    assert w11_ch_path.is_file(), f"Missing {w11_ch_path}"
    ch_w11 = pd.read_parquet(w11_ch_path)
    ch_base = channels["iceberg_backfill"]
    assert len(ch_w11) == len(ch_base) == len(base)

    base_ic = ch_base["iceberg_hybrid"].to_numpy(dtype=np.float64)
    w11_ic = ch_w11["iceberg_hybrid"].to_numpy(dtype=np.float64)

    no_g2_mask = base["in_shortlist"].to_numpy(dtype=bool) & (~base["has_glacier"].to_numpy(dtype=bool))
    with_g2_mask = ~no_g2_mask
    # Verify with_g2 rows are 100% bit-exact
    fin_wg2 = with_g2_mask & np.isfinite(base_ic) & np.isfinite(w11_ic)
    max_wg2_diff = float(np.max(np.abs(base_ic[fin_wg2] - w11_ic[fin_wg2]))) if fin_wg2.any() else 0.0

    # Gate #4: Check score-scale std ratio (overall & per-molecule mean std) on no_g2 rows
    fin_ng2 = no_g2_mask & np.isfinite(base_ic) & np.isfinite(w11_ic)
    std_base_all = float(np.std(base_ic[fin_ng2]))
    std_w11_all = float(np.std(w11_ic[fin_ng2]))
    ratio_all = std_w11_all / max(1e-12, std_base_all)

    sub_ng2 = base[no_g2_mask].copy()
    sub_ng2["base_ic"] = base_ic[no_g2_mask]
    sub_ng2["w11_ic"] = w11_ic[no_g2_mask]

    blend_ic = _zscore_calibrated_blend(
        base_ic, w11_ic, base["molecule_id"].astype(str).to_numpy(), no_g2_mask, w_new=0.5
    )
    sub_ng2["blend50_ic"] = blend_ic[no_g2_mask]

    ch_blend = ch_base.copy()
    ch_blend["iceberg_hybrid"] = blend_ic
    blend_path = EVAL_DIR / "iceberg_backfill_w11_blend50.parquet"
    ch_blend.to_parquet(blend_path, index=False)

    # Per-molecule std ratio & correlation
    mol_stds_b, mol_stds_w, mol_corrs = [], [], []
    for _, g in sub_ng2.groupby("molecule_id", sort=False):
        b = g["base_ic"].to_numpy(dtype=np.float64)
        w = g["w11_ic"].to_numpy(dtype=np.float64)
        f = np.isfinite(b) & np.isfinite(w)
        if int(f.sum()) >= 3:
            sb, sw = float(np.std(b[f])), float(np.std(w[f]))
            if sb > 1e-12 and sw > 1e-12:
                mol_stds_b.append(sb)
                mol_stds_w.append(sw)
                mol_corrs.append(float(np.corrcoef(b[f], w[f])[0, 1]))
    mean_std_ratio = float(np.mean(mol_stds_w) / max(1e-12, np.mean(mol_stds_b)))

    # Standalone MRR@25 on all 38 no_g2, by dataset, and by adduct_csv
    mol_meta = molecules.set_index(molecules["molecule_id"].astype(str))
    sub_ng2["adducts_csv"] = sub_ng2["molecule_id"].astype(str).map(mol_meta["adducts_csv"])
    truth = J._load_truth_keys(tuple(sorted(sub_ng2["dataset"].astype(str).unique().tolist())), base=base)

    mrr_base_all, pm_base = _mrr25_for_col(sub_ng2, "base_ic", truth)
    mrr_w11_all, pm_w11 = _mrr25_for_col(sub_ng2, "w11_ic", truth)
    mrr_b50_all, pm_b50 = _mrr25_for_col(sub_ng2, "blend50_ic", truth)

    by_dataset: dict[str, Any] = {}
    for ds, g in sub_ng2.groupby("dataset", sort=False):
        mb, _ = _mrr25_for_col(g, "base_ic", truth)
        mw, _ = _mrr25_for_col(g, "w11_ic", truth)
        m50, _ = _mrr25_for_col(g, "blend50_ic", truth)
        by_dataset[str(ds)] = {
            "n_mols": int(g["molecule_id"].nunique()),
            "base_mrr25": round(mb, 5),
            "w11_mrr25": round(mw, 5),
            "delta_w11": round(mw - mb, 5),
            "blend50_mrr25": round(m50, 5),
            "delta_blend50": round(m50 - mb, 5),
        }

    by_adduct: dict[str, Any] = {}
    for add, g in sub_ng2.groupby("adducts_csv", sort=False):
        mb, _ = _mrr25_for_col(g, "base_ic", truth)
        mw, _ = _mrr25_for_col(g, "w11_ic", truth)
        m50, _ = _mrr25_for_col(g, "blend50_ic", truth)
        by_adduct[str(add)] = {
            "n_mols": int(g["molecule_id"].nunique()),
            "base_mrr25": round(mb, 5),
            "w11_mrr25": round(mw, 5),
            "delta_w11": round(mw - mb, 5),
            "blend50_mrr25": round(m50, 5),
            "delta_blend50": round(m50 - mb, 5),
        }

    # Official judge.py cube --tier dev04 runs
    print("[judge] Running judge.py cube --tier dev04 (pure swap & calibrated 50/50 blend vs wave_d_s4_t1a & t1a_v2)...")
    j_t1a_swap = run_judge_with_channel(
        cdir, meta, molecules, base, channels, ch_w11,
        baseline_name="wave_d_s4_t1a",
        out_json=RESULTS_DIR / "judge_dev04_t1a_swap.json",
    )
    j_t1a_b50 = run_judge_with_channel(
        cdir, meta, molecules, base, channels, ch_blend,
        baseline_name="wave_d_s4_t1a",
        out_json=RESULTS_DIR / "judge_dev04_t1a_blend50.json",
    )
    j_t1av2_swap = run_judge_with_channel(
        cdir, meta, molecules, base, channels, ch_w11,
        baseline_name="wave_d_s4_t1a",
        spec_overrides={"light_lib_cutoff": 0.80},
        out_json=RESULTS_DIR / "judge_dev04_t1av2_swap.json",
    )
    j_t1av2_b50 = run_judge_with_channel(
        cdir, meta, molecules, base, channels, ch_blend,
        baseline_name="wave_d_s4_t1a",
        spec_overrides={"light_lib_cutoff": 0.80},
        out_json=RESULTS_DIR / "judge_dev04_t1av2_blend50.json",
    )

    def _extract_slices(j_res: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"verdict": j_res.get("verdict"), "reasons": j_res.get("reasons")}
        rep = j_res.get("report", {})
        for mode in ("noref", "twins", "nolib"):
            slices = rep.get(mode, {})
            out[mode] = {}
            for sname in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4", "np_na_k", "np_cho"):
                if sname in slices:
                    s = slices[sname]
                    out[mode][sname] = {
                        "diff": round(float(s.get("diff", 0.0)), 5),
                        "ci_lo": round(float(s.get("ci_lo", 0.0)), 5),
                        "ci_hi": round(float(s.get("ci_hi", 0.0)), 5),
                        "better": int(s.get("better", 0)),
                        "worse": int(s.get("worse", 0)),
                    }
        return out

    summary = {
        "schema": "w11_multiplex_iceberg_full_eval/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "with_g2_max_abs_diff": max_wg2_diff,
        "gate4_score_scale": {
            "n_no_g2_rows": int(fin_ng2.sum()),
            "overall_std_base": round(std_base_all, 5),
            "overall_std_w11": round(std_w11_all, 5),
            "overall_std_ratio": round(ratio_all, 4),
            "mean_within_mol_std_ratio": round(mean_std_ratio, 4),
            "mean_within_mol_pearson": round(float(np.mean(mol_corrs)), 4) if mol_corrs else None,
            "within_1_25x_gate": (0.80 <= mean_std_ratio <= 1.25),
        },
        "standalone_all38_no_g2": {
            "n_mols": len(pm_base),
            "base_mrr25": round(mrr_base_all, 5),
            "w11_swap_mrr25": round(mrr_w11_all, 5),
            "delta_w11_swap": round(mrr_w11_all - mrr_base_all, 5),
            "gate_swap_ge_0_030": (mrr_w11_all - mrr_base_all) >= 0.030,
            "blend50_mrr25": round(mrr_b50_all, 5),
            "delta_blend50": round(mrr_b50_all - mrr_base_all, 5),
            "gate_blend50_ge_0_030": (mrr_b50_all - mrr_base_all) >= 0.030,
            "by_dataset": by_dataset,
            "by_adduct": by_adduct,
        },
        "judge_dev04": {
            "t1a_swap": _extract_slices(j_t1a_swap),
            "t1a_blend50": _extract_slices(j_t1a_b50),
            "t1av2_swap": _extract_slices(j_t1av2_swap),
            "t1av2_blend50": _extract_slices(j_t1av2_b50),
        },
    }
    out_path = RESULTS_DIR / "full_eval_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
