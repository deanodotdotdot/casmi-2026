"""Phase-2 ablation ladder: unrounded readings and paired differences from the saved OOF reports (CPU, no refit).

Reads `oof_report_<tag>.json` for the GPU-feature readings (Phase 1, one-hop, +two-hop, +two-hop+de novo) and the
`paired_*.json` files written by `paired_gpu_vs_cpu.py`; writes `phase2_ladder.json` and prints a Markdown table.

    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/ladder_readings.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
READINGS = {"phase1 (biased one-hop order)": "gpu_phase1", "p2_reach": "gpu_p2_reach",
            "p2_twohop": "gpu_p2_twohop", "p2_full": "gpu_p2_full"}
PAIRED = {"+twohop vs reach": "paired_p2_twohop_vs_reach.json", "+twohop+denovo vs reach": "paired_p2_full_vs_reach.json",
          "+denovo vs twohop": "paired_p2_full_vs_twohop.json", "p2_full vs phase1": "paired_p2_full_vs_phase1.json",
          "p2_twohop vs phase1": "paired_p2_twohop_vs_phase1.json",
          "reach GPU vs CPU features": "paired_p2_reach_gpu_vs_cpu.json"}
MODES = ("rank4plus", "rank23_strict", "rank13_cal")
H_CAP = {"rank4plus": 0.0, "rank23_strict": 0.0, "rank13_cal": 0.002}
ANCH = [(d, p) for d in ("enveda_0_4", "timsbench") for p in ("cond_a", "cond_b", "cluster_out", "joint")]


def main() -> int:
    out = {"readings": {}, "paired": {}, "blind_p2_full": {}}
    for name, tag in READINGS.items():
        r = json.loads((HERE / f"oof_report_{tag}.json").read_text())
        out["readings"][name] = {}
        for m in MODES:
            rd = r["full"][m]["readings"]
            out["readings"][name][m] = {
                "weighted": rd["weighted"], "H_top1": rd["H_top1"], "H_top1_count": rd["H_top1_count"],
                "H_top1_within_cap": bool(rd["H_top1"] <= H_CAP[m] + 1e-12),
                "by_condition": {c: {k: v[k] for k in ("diff", "ci95") if k in v} for c, v in rd["by_condition"].items()},
                "anchors": {f"{d}/{p}": {k: v for k, v in rd["anchors"][d][p].items() if k != "regressions"}
                            for d, p in ANCH}}
            if name == "p2_full":
                out["blind_p2_full"][m] = r["blind"][m]["readings"]["weighted"]
    for name, f in PAIRED.items():
        p = json.loads((HERE / f).read_text())
        out["paired"][name] = {"a": p["a"], "b": p["b"], **{m: p["b_minus_a"][m] for m in MODES}}
    (HERE / "phase2_ladder.json").write_text(json.dumps(out, indent=2) + "\n")
    print("| reading | mode | weighted [95% CI] | H_top1 (n) | Enveda A / B / cluster-out / joint | TIMS A / B / cluster-out / joint |")
    print("|---|---|---|---|---|---|")
    for name, mm in out["readings"].items():
        for m, v in mm.items():
            w = v["weighted"]
            a = v["anchors"]
            ev = " / ".join(f"{a[f'enveda_0_4/{p}']['diff']:+.6f}" for p in ("cond_a", "cond_b", "cluster_out", "joint"))
            tb = " / ".join(f"{a[f'timsbench/{p}']['diff']:+.6f}" for p in ("cond_a", "cond_b", "cluster_out", "joint"))
            cap = "" if v["H_top1_within_cap"] else " **over cap**"
            print(f"| {name} | {m} | {w['diff']:+.6f} [{w['ci95'][0]:+.4f}, {w['ci95'][1]:+.4f}] | "
                  f"{v['H_top1']:.4f} ({v['H_top1_count']}){cap} | {ev} | {tb} |")
    print()
    print("| paired (b - a, per molecule) | mode | m6_sub1 [95% CI] | Enveda Cond B | Enveda cluster-out | "
          "TIMS Cond B | TIMS cluster-out |")
    print("|---|---|---|---|---|---|---|")
    for name, pv in out["paired"].items():
        for m in MODES:
            d = pv[m]
            f = lambda k: f"{d[k]['diff']:+.6f} [{d[k]['ci95'][0]:+.4f}, {d[k]['ci95'][1]:+.4f}]" if k in d else "n/a"
            print(f"| {name} | {m} | {f('weighted_m6_sub1')} | {f('enveda_0_4/cond_b')} | {f('enveda_0_4/cluster_out')} | "
                  f"{f('timsbench/cond_b')} | {f('timsbench/cluster_out')} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
