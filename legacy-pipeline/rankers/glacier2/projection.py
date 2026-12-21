"""The Kaggle time of a glacier2 variant (results/rankers/glacier2/README.md, "The Kaggle projection") from its laptop
probe at 4 CPUs (rankers/glacier2/kernel_probe.sh: predict/run.py on the placeholder, an empty GLACIER cache) and S1's
kernel v15 (results/kaggle/v15/timing.json and log.txt: 5,778.8 s in all, GLACIER 4,083.2 s for 37,565 simulations):
(1) 6 times the probe's total (the scope branch's rule of thumb); (2) calibrated on v15: v15's total with its GLACIER
stage replaced by the probe's simulations (glacier's and glacier2's) at v15's seconds per simulation, plus the probe's
other extra-scorer time beyond S1's (glacier2's comparisons) at 6 times; (3) as (2) at 129 ms per simulation (kernel
v13's rate, the brief's).

  .venv/bin/python -I rankers/glacier2/projection.py --method merge_rerank_combined3_regroup_top300_glacier2 --out results/rankers/glacier2/kernel_projection.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

PROBE = ROOT / "build" / "rankers" / "glacier2" / "kernel_probe"
V15 = ROOT / "results" / "kaggle" / "v15"
FACTOR, KAGGLE_SIM_S, LIMIT_S = 6.0, 0.129, 9 * 3600.0


def simulations(log_text: str) -> dict:
    """Simulation counts and seconds per scorer from a run's log (glacier's line 'glacier: N simulations in S s', glacier2's
    'glacier2: N simulations (...) in S s'; glacier2's [M+H]+ / [M+Na]+ ones also appear as a glacier line)."""
    out = {"glacier": [0, 0.0], "glacier2": [0, 0.0], "glacier2_other": 0}
    for line in log_text.splitlines():
        m = re.search(r"\bglacier: ([0-9,]+) simulations in ([0-9.]+) s", line)
        if m:
            out["glacier"][0] += int(m.group(1).replace(",", ""))
            out["glacier"][1] += float(m.group(2))
        m = re.search(r"glacier2: ([0-9,]+) simulations \(([0-9,]+) \[M\+H\]\+ / \[M\+Na\]\+, ([0-9,]+) other\) in ([0-9.]+) s", line)
        if m:
            out["glacier2"][0] += int(m.group(1).replace(",", ""))
            out["glacier2"][1] += float(m.group(4))
            out["glacier2_other"] += int(m.group(3).replace(",", ""))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lap = json.loads((PROBE / f"{a.method}_timing.json").read_text())
    sims = simulations((PROBE / f"{a.method}.log").read_text())
    kag = json.loads((V15 / "timing.json").read_text())
    m = re.search(r"glacier: ([0-9,]+) simulations in ([0-9.]+) s", (V15 / "log.txt").read_text())
    k_sims, k_s = int(m.group(1).replace(",", "")), float(m.group(2))
    per = k_s / k_sims
    total_sims = sims["glacier"][0] + sims["glacier2_other"]  # every simulation once: glacier's lines hold glacier2's [M+H]+ / [M+Na]+ ones
    rr = lap["stages_s"]["rerank"]
    has_glacier = "extra_glacier_s" in rr
    g2_compare = max(0.0, rr.get("extra_glacier2_s", 0.0) - sims["glacier2"][1])  # glacier2's stage less its simulations (its own line covers both kinds)
    v15_compare = kag["stages_s"]["rerank"]["extra_glacier_s"] - k_s  # glacier's comparisons on Kaggle
    base = kag["total_s"] - kag["stages_s"]["rerank"]["extra_glacier_s"]
    rest = (v15_compare if has_glacier else 0.0) + FACTOR * g2_compare

    def proj(rate):
        return round(base + total_sims * rate + rest, 1)

    doc = {"method": a.method, "laptop": {"total_s": lap["total_s"], "rerank": rr, "simulations": sims, "simulations_total": total_sims,
                                          "glacier2_compare_s": round(g2_compare, 1)},
           "kaggle_v15": {"total_s": kag["total_s"], "extra_glacier_s": kag["stages_s"]["rerank"]["extra_glacier_s"], "glacier_simulations": k_sims,
                          "glacier_simulation_s": k_s, "s_per_simulation": round(per, 4), "glacier_compare_s": round(v15_compare, 1)},
           "projection_6x_s": round(FACTOR * lap["total_s"], 1),
           "projection_calibrated_s": proj(per), "projection_calibrated_129ms_s": proj(KAGGLE_SIM_S),
           "glacier_stage_hours_at_v15_rate": round((total_sims * per + rest) / 3600, 2),
           "glacier_stage_hours_at_129ms": round((total_sims * KAGGLE_SIM_S + rest) / 3600, 2), "limit_s": LIMIT_S}
    import benchmark.scorer as BS
    from benchmark.scorer import read_submission
    BS.KEY_CACHE = ROOT / "build" / "rankers" / "glacier2" / "benchmark_key_cache.parquet"  # this branch's copy (the shared one is never written)
    ans = pd.read_parquet(ROOT / "build" / "predict" / "placeholder_answers.parquet")
    sub = read_submission(PROBE / f"{a.method}.csv")
    sc, _ = BS.score(sub, ans, slices=())
    doc["placeholder"] = {k: (round(float(sc[k]), 4) if isinstance(sc[k], float) else sc[k]) for k in ("n", "mrr", "hit@1", "hit@25")}
    dry = ROOT / "results" / "rankers" / "combined3_regroup_top300" / "dry_run_submission.csv"  # S1's dry run (macOS, 4 CPUs)
    if dry.exists():
        d = read_submission(dry)
        la = {str(m): str(g).split(";") for m, g in zip(sub["molecule_id"], sub["smiles"])}
        lb = {str(m): str(g).split(";") for m, g in zip(d["molecule_id"], d["smiles"])}
        doc["against_s1_dry_run"] = {"molecules": len(la), "same_list": sum(la[m] == lb.get(m) for m in la),
                                     "same_first_guess": sum(la[m][:1] == lb.get(m, [])[:1] for m in la)}
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
