"""Tables of the OOF reports: per condition, stratum-weighted (m6_sub1_calibrated, m6_joint, default), H_top1, and the
Enveda natural products / TIMS Bench plant standards anchors (unrounded). Weighted values are sum(w_c * mean diff_c):
every cohort molecule is present in all five conditions, so this equals the per-molecule weighted mean.

    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/summarize_readings.py cpu_phase0 gpu_phase1
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from pipeline.c3_placer import schema as S  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402

HERE = Path(__file__).resolve().parent
STRATUM = {"C1": "Class1_twins", "C2A": "Class2A_coconut", "C2B": "Class2B_unannot", "C3A": "Class3A_1hop",
           "C3B": "Class3B_cluster"}


def main(tags: list[str]) -> int:
    out = {}
    for tag in tags:
        r = json.loads((HERE / f"oof_report_{tag}.json").read_text())
        res = {"base_by_condition": r["base_by_condition"], "model_health_exit": r["final_model"]["model_health_exit"]}
        for arm in ("full", "blind"):
            if arm not in r:
                continue
            for mode in ("rank4plus", "rank23_strict", "rank13_cal"):
                rd = r[arm][mode]["readings"]
                bc = {c: rd["by_condition"][c] for c in S.CONDITIONS}
                w = {}
                for preset in ("m6_sub1_calibrated", "m6_joint", "default"):
                    W = BAC.BOARD_WEIGHT_PRESETS[preset]
                    tot = sum(W.values())
                    w[preset] = {
                        "base": sum(W[S.COND_TO_STRATUM[c]] * bc[c]["mrr_base"] for c in S.CONDITIONS) / tot,
                        "diff": sum(W[S.COND_TO_STRATUM[c]] * bc[c]["diff"] for c in S.CONDITIONS) / tot}
                res[f"{arm}/{mode}"] = {"weighted": w, "weighted_ci95_m6_sub1": rd["weighted"]["ci95"],
                                        "by_condition": {c: {k: bc[c][k] for k in ("n", "mrr_base", "mrr_new", "diff", "ci95",
                                                                              "n_improved", "n_harmed", "h_top1_count",
                                                                              "rank1_gain_count")} for c in S.CONDITIONS},
                                        "H_top1": rd["H_top1"], "anchors": rd["anchors"],
                                        "chosen": r[arm][mode]["chosen"]}
        out[tag] = res
    (HERE / "readings_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for tag, res in out.items():
        print(f"== {tag} (model_health exit {res['model_health_exit']})")
        for k, v in res.items():
            if "/" not in k:
                continue
            w = v["weighted"]
            print(f"  {k:22s} m6_sub1 {w['m6_sub1_calibrated']['diff']:+.6f} {v['weighted_ci95_m6_sub1']}  "
                  f"m6_joint {w['m6_joint']['diff']:+.6f}  H_top1 {v['H_top1']:.6f}")
            print("     " + "  ".join(f"{c} {v['by_condition'][c]['diff']:+.6f}" for c in S.CONDITIONS))
            for an, a in v["anchors"].items():
                print(f"     {an:11s} " + "  ".join(f"{lab} {a[lab]['diff']:+.6f} [{a[lab]['ci95'][0]:+.4f},{a[lab]['ci95'][1]:+.4f}]"
                                                    for lab in ("cond_a", "cond_b", "cluster_out", "joint")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["cpu_phase0", "gpu_phase1"]))
