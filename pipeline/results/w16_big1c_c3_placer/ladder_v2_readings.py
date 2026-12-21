"""Policy-grid v2 (#262) readings: unrounded nested OOF table and paired differences (CPU, no refit).

Reads `oof_report_gpu_p2_{reach,twohop,full_top4}_v2.json`, `oof_report_gpu_p2_twohop_v2_blind.json` and the
`paired_v2_*.json` files from `paired_gpu_vs_cpu.py`; writes `phase2_ladder_v2.json` and prints Markdown tables.

    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/ladder_v2_readings.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
READINGS = {"p2_reach": "gpu_p2_reach_v2", "p2_twohop": "gpu_p2_twohop_v2", "p2_full_top4": "gpu_p2_full_top4_v2"}
PAIRED = {"p2_twohop - p2_reach": "paired_v2_twohop_vs_reach.json",
          "p2_full_top4 - p2_twohop": "paired_v2_top4_vs_twohop.json"}
MODES = ("rank4plus", "rank23_strict", "rank13_cal", "rank13_safe")
CAP = {"rank4plus": 0.0, "rank23_strict": 0.0, "rank13_cal": 0.002, "rank13_safe": 0.002}
P4 = ("cond_a", "cond_b", "cluster_out", "joint")


def main() -> int:
    out = {"readings": {}, "paired": {}, "blind": {}, "checkpoints": {}}
    for name, tag in READINGS.items():
        r = json.loads((HERE / f"oof_report_{tag}.json").read_text())
        ck = ROOT / "build" / r["final_model"]["checkpoint"]
        out["checkpoints"][name] = {"path": str(ck.relative_to(ROOT)), "sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
                                    "model_health_exit": r["final_model"]["model_health_exit"],
                                    "deploy_policies": r["deploy_policies"]}
        out["readings"][name] = {}
        for m in MODES:
            rd = r["full"][m]["readings"]
            out["readings"][name][m] = {
                "weighted": rd["weighted"], "H_top1": rd["H_top1"], "H_top1_count": rd["H_top1_count"],
                "H_top1_within_cap": bool(rd["H_top1"] <= CAP[m] + 1e-12),
                "noop_folds": sum(1 for v in r["full"][m]["chosen"].values() if v["policy"]["theta"] > 1),
                "C3A": rd["by_condition"]["B_tier3a"]["diff"], "C3B": rd["by_condition"]["B_tier3b"]["diff"],
                "anchors": {f"{d}/{p}": {k: v for k, v in rd["anchors"][d][p].items() if k != "regressions"}
                            for d in ("enveda_0_4", "timsbench") for p in P4}}
    b = HERE / "oof_report_gpu_p2_twohop_v2_blind.json"
    if b.exists():
        r = json.loads(b.read_text())
        out["blind"]["p2_twohop"] = {m: r["blind"][m]["readings"]["weighted"] for m in MODES}
    for name, f in PAIRED.items():
        p = json.loads((HERE / f).read_text())
        out["paired"][name] = {"a": p["a"], "b": p["b"], **{m: p["b_minus_a"][m] for m in MODES}}
    (HERE / "phase2_ladder_v2.json").write_text(json.dumps(out, indent=2) + "\n")
    print("| table | rule | m6_sub1 [95% CI] | H_top1 (n) | C3A | C3B | Enveda A / B / CO / Joint | TIMS A / B / CO / Joint |")
    print("|---|---|---|---|---|---|---|---|")
    for name, mm in out["readings"].items():
        for m, v in mm.items():
            w = v["weighted"]
            a = v["anchors"]
            f = lambda d: " / ".join(f"{a[f'{d}/{p}']['diff']:+.6f}" for p in P4)
            flag = "" if v["H_top1_within_cap"] else " over cap"
            noop = f"; {v['noop_folds']} no-op folds" if v["noop_folds"] else ""
            print(f"| {name} | {m} | {w['diff']:+.6f} [{w['ci95'][0]:+.4f}, {w['ci95'][1]:+.4f}] | "
                  f"{v['H_top1']:.4f} ({v['H_top1_count']}){flag}{noop} | {v['C3A']:+.4f} | {v['C3B']:+.4f} | "
                  f"{f('enveda_0_4')} | {f('timsbench')} |")
    print()
    print("| paired (per molecule) | rule | m6_sub1 [95% CI] | C3A | C3B | Enveda A / B / CO | TIMS A / B / CO |")
    print("|---|---|---|---|---|---|---|")
    for name, pv in out["paired"].items():
        for m in MODES:
            d = pv[m]
            g = lambda k: f"{d[k]['diff']:+.6f}"
            print(f"| {name} | {m} | {d['weighted_m6_sub1']['diff']:+.6f} [{d['weighted_m6_sub1']['ci95'][0]:+.4f}, "
                  f"{d['weighted_m6_sub1']['ci95'][1]:+.4f}] | {g('B_tier3a')} | {g('B_tier3b')} | "
                  + " / ".join(g(f"enveda_0_4/{p}") for p in P4[:3]) + " | "
                  + " / ".join(g(f"timsbench/{p}") for p in P4[:3]) + " |")
    print()
    for name, c in out["checkpoints"].items():
        print(f"- `{name}`: `{c['path']}`, SHA-256 `{c['sha256']}`, model_health exit {c['model_health_exit']}")
    if out["blind"]:
        print("- spectrum-blind `p2_twohop`: " + ", ".join(f"{m} {v['diff']:+.6f}" for m, v in out["blind"]["p2_twohop"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
