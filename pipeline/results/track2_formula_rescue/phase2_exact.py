"""Phase 2 of Idea #22: exact (unrounded) paired differences and the fate of the rescued answers.

Reads the ranked folders that `phase2_judge.py` wrote (this checkout's `build/track2_formula_rescue/phase2/eval/`)
and the frozen `wave_d_s4_t1a` baseline, scores them with `judge.score_ranked_dir` (the harness's rule: reciprocal
rank of the first answer within the top 25), and recomputes `Net@25% = 0.75 H + 0.25 G` per molecule for the baseline
(`live_v1_reachv2`) and the variant (`live_rescue_v1_reachv2`). Writes `phase2_judge/phase2_exact.json`:

- the paired difference per slice with its 95% bootstrap interval, unrounded (10,000 draws, seed 2026, the
  harness's `_boot_ci` procedure), and the share of draws at or below zero;
- for the molecules whose answer only the rescue reaches (`phase2_recheck.json`, kept by the pre-filter): the
  Condition-B place under the baseline and under the variant;
- every dev04 molecule whose answer enters or leaves the Condition-B top 25.

Reads no CASMI file. `.venv/bin/python -I pipeline/results/track2_formula_rescue/phase2_exact.py`
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.paths import OUT

HERE = Path(__file__).resolve().parent
EVAL = OUT / "track2_formula_rescue" / "phase2" / "eval"
BASE, VAR = "live_v1_reachv2", "live_rescue_v1_reachv2"
MODES = ("noref", "twins")
SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "public_np_0_4",
          "gnps_0_4", "dev_0_4")
N_BOOT, SEED = 10_000, 2026


def boot(v: np.ndarray) -> dict:
    n = len(v)
    if n == 0 or np.all(np.abs(v) <= 1e-15):
        return {"lo": 0.0, "hi": 0.0, "share_le_0": 1.0}
    rng = np.random.default_rng(SEED)
    means = np.empty(N_BOOT)
    for s in range(0, N_BOOT, 1000):
        k = min(1000, N_BOOT - s)
        means[s:s + k] = v[rng.integers(0, n, size=(k, n))].mean(axis=1)
    return {"lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975)),
            "share_le_0": float((means <= 0.0).mean())}


def frame(root: Path, mode: str, truth, mids) -> pd.DataFrame:
    parts = {}
    for cond in ("cond_a", "cond_b"):
        d = pd.concat([J.score_ranked_dir(root / cond / mode / ds, truth) for ds in DC.DEV_DATASETS], ignore_index=True)
        parts[cond] = d.set_index("molecule_id").reindex(mids)
    return pd.DataFrame({"rrA": np.nan_to_num(parts["cond_a"]["rr"].to_numpy(np.float64)),
                         "rrB": np.nan_to_num(parts["cond_b"]["rr"].to_numpy(np.float64)),
                         "plA": parts["cond_a"]["place"].to_numpy(np.float64),
                         "plB": parts["cond_b"]["place"].to_numpy(np.float64)}, index=mids)


def main() -> int:
    _, molecules, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    masks = J.build_slice_masks(molecules, tier="dev04")
    mids = molecules["molecule_id"].astype(str).tolist()
    ds_of = dict(zip(mids, molecules["dataset"].astype(str)))
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, MODES)
    recheck = json.loads((HERE / "phase2_recheck.json").read_text())
    out: dict = {"n_boot": N_BOOT, "seed": SEED, "paired": {}, "rescued_answers": {}, "top25_B_changes": {}}
    for mode in MODES:
        b0 = pd.concat([J.score_ranked_dir(base_dirs[(ds, mode)], truth) for ds in DC.DEV_DATASETS], ignore_index=True)
        rr0 = np.nan_to_num(b0.set_index("molecule_id").reindex(mids)["rr"].to_numpy(np.float64))
        fb = frame(EVAL / "variants" / BASE, mode, truth, mids)
        fv = frame(EVAL / "variants" / VAR, mode, truth, mids)
        net_b = 0.75 * (fb["rrA"].to_numpy() - rr0) + 0.25 * fb["rrB"].to_numpy()
        net_v = 0.75 * (fv["rrA"].to_numpy() - rr0) + 0.25 * fv["rrB"].to_numpy()
        d = net_v - net_b
        dh = 0.75 * (fv["rrA"].to_numpy() - fb["rrA"].to_numpy())
        dg = 0.25 * (fv["rrB"].to_numpy() - fb["rrB"].to_numpy())
        pm = {}
        for s in SLICES:
            m = masks[s]
            pm[s] = {"n": int(m.sum()), "base_net25": float(net_b[m].mean()), "var_net25": float(net_v[m].mean()),
                     "delta_net25": float(d[m].mean()), "ci95": boot(d[m]),
                     "delta_from_condA_harm_term": float(dh[m].mean()), "delta_from_condB_gain_term": float(dg[m].mean()),
                     "n_better": int((d[m] > 1e-12).sum()), "n_worse": int((d[m] < -1e-12).sum())}
        out["paired"][mode] = pm
        resc = []
        for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress"):
            for r in recheck["datasets"][ds][mode]["molecules"]:
                if r["answer_in_live_pool"] or not r["kept_by_prefilter"]:
                    continue
                m = r["molecule_id"]
                pb, pv = fb.at[m, "plB"], fv.at[m, "plB"]
                resc.append({"molecule_id": m, "dataset": ds, "np_0_4": r["np_0_4"],
                             "plB_base": None if not np.isfinite(pb) else float(pb),
                             "plB_var": None if not np.isfinite(pv) else float(pv)})
        np_r = [x for x in resc if x["np_0_4"]]
        out["rescued_answers"][mode] = {
            "np_0_4_n": len(np_r), "np_0_4_in_top25_B_variant": sum(1 for x in np_r if x["plB_var"] is not None),
            "np_0_4_places_B_variant": sorted(x["plB_var"] for x in np_r if x["plB_var"] is not None),
            "gnps_n": sum(1 for x in resc if x["dataset"] == "gnps_timstof_stress"),
            "gnps_in_top25_B_variant": sum(1 for x in resc if x["dataset"] == "gnps_timstof_stress" and x["plB_var"] is not None),
            "molecules": resc,
        }
        enter = [m for m in mids if masks["dev_0_4"][mids.index(m)] and not np.isfinite(fb.at[m, "plB"]) and np.isfinite(fv.at[m, "plB"])]
        leave = [m for m in mids if masks["dev_0_4"][mids.index(m)] and np.isfinite(fb.at[m, "plB"]) and not np.isfinite(fv.at[m, "plB"])]
        out["top25_B_changes"][mode] = {
            "enter": len(enter), "leave": len(leave),
            "enter_by_dataset": pd.Series([ds_of[m] for m in enter], dtype=str).value_counts().to_dict(),
            "leave_by_dataset": pd.Series([ds_of[m] for m in leave], dtype=str).value_counts().to_dict(),
            "leave_molecules": [{"molecule_id": m, "dataset": ds_of[m], "plB_base": float(fb.at[m, "plB"])} for m in leave],
        }
        a = pm["np_annotated"]
        print(f"[{mode}] np_annotated d={a['delta_net25']:+.6f} CI [{a['ci95']['lo']:+.6f}, {a['ci95']['hi']:+.6f}] "
              f"P(<=0)={a['ci95']['share_le_0']:.3f}; rescued np in top25 {out['rescued_answers'][mode]['np_0_4_in_top25_B_variant']}"
              f"/{out['rescued_answers'][mode]['np_0_4_n']}; B top25 enter {len(enter)} leave {len(leave)}", flush=True)
    out["casmi_files_read"] = 0
    (HERE / "phase2_judge" / "phase2_exact.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
