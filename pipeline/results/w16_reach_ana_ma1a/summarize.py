"""Tables for the README and summary.json from the nested OOF reports (no data read; JSON records only).

    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/summarize.py REPORT.json [REPORT.json ...]

For each report (one base) and each arm != base: boardsim_ac dev_2_3 (m6_sub1_calibrated, m6_joint, overall, C1, C2A,
C2B, C3A, C3B, H_top1, rank-1 flips) against the Base arm, and the `judge.py lao` dev04 slices (np_annotated,
enveda_0_4, timsbench, dev_pubchem_only, dev_0_4: ΔNet@25% with its interval) against the Base arm, noref and twins,
plus Cond A harm (Enveda + TIMS Bench Cond A regressions, rank-1 flips against the shipped list).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

STRATA = {"C1": "Class1_twins", "C2A": "Class2A_coconut", "C2B": "Class2B_unannot", "C3A": "Class3A_1hop",
          "C3B": "Class3B_cluster"}
SLICES = ["np_annotated", "enveda_0_4", "timsbench", "dev_pubchem_only", "dev_0_4"]


def _ci(c):
    return f"[{c[0]:+.4f}, {c[1]:+.4f}]" if c else ""


def board_rows(r: dict, arm: str) -> dict:
    d = r["dev_2_3"].get(f"{arm}_vs_base")
    if d is None:
        return {}
    e = d["expected_board_mrr"]
    out = {"m6_sub1_calibrated": (e["m6_sub1_calibrated"]["delta"], e["m6_sub1_calibrated"]["ci95"]),
           "m6_joint": (e["m6_joint"]["delta"], e["m6_joint"]["ci95"]),
           "overall": (d["overall"]["delta"], d["overall"]["ci95"])}
    for short, key in STRATA.items():
        s = d["per_stratum"].get(key)
        if s:
            out[short] = (s["delta"], s.get("ci95"))
    out["H_top1"] = (d["h_top1_indb"]["cand"], None)
    out["rank1_flips_vs_shipped"] = (r["dev_2_3"]["rank1_flips_vs_shipped"][arm], None)
    return out


def judge_rows(r: dict, arm: str, mode: str) -> dict:
    j = r["dev04"][mode].get(f"judge_{arm}_vs_base")
    if not j:
        return {}
    jj = json.loads(Path(j["json"]).read_text())
    sl = jj["slices"]
    out = {"verdict": j["verdict"], "reasons": j["reasons"]}
    for s in SLICES:
        v = sl.get(s) or {}
        out[s] = (v.get("delta_net_p25"), v.get("delta_net_p25_ci95"), v.get("n"), v.get("H_top1"))
    cmp = r["dev04"][mode][f"{arm}_vs_base"]
    out["enveda_tims_joint_mrr"] = (cmp["enveda_0_4+timsbench"]["joint_6_1"]["delta"], cmp["enveda_0_4+timsbench"]["joint_6_1"]["ci95"])
    out["cond_a_harm_enveda_tims"] = cmp.get("enveda_timsbench_cond_a_regressions")
    out["rank1_flips_vs_shipped"] = r["dev04"][mode]["rank1_flips_vs_shipped"][arm]
    return out


def pool_rows(r: dict) -> dict:
    out = {}
    for name, pm in (("dev04_cond_b", r["dev04"]["noref"].get("pool_metrics_cond_b")),
                     ("dev04_cond_b_enveda_tims", r["dev04"]["noref"].get("pool_metrics_cond_b_enveda_tims")),
                     ("boardsim_tier3b", r["dev_2_3"].get("pool_metrics_class3b_tier3b")),
                     ("boardsim_class3a", r["dev_2_3"].get("pool_metrics_class3a"))):
        if pm:
            out[name] = {"pools_with_answer": pm["pools_with_answer"], "rows": pm["rows"], "scores": pm["scores"]}
    return out


def summarize(paths) -> dict:
    res = {}
    for p in paths:
        r = json.loads(Path(p).read_text())
        base = r["protocol"]["base"].get("name", "cv2_0492")
        arms = [a for a in r["protocol"]["arms"] if a != "base"]
        res[base] = {"report": str(p), "arms": {a: {"boardsim_dev_2_3": board_rows(r, a),
                                                     "dev04_noref": judge_rows(r, a, "noref"),
                                                     "dev04_twins": judge_rows(r, a, "twins")} for a in arms},
                     "base_vs_shipped": {"boardsim_m6_sub1": r["dev_2_3"]["base_vs_shipped"]["expected_board_mrr"]["m6_sub1_calibrated"],
                                         "judge_noref": (r["dev04"]["noref"].get("judge_base_vs_shipped") or {}).get("verdict")},
                     "pools": pool_rows(r), "replay_parity": r.get("shipped_replay_parity", {}).get("n_diff"),
                     "pool_scores": r.get("pool_scores")}
    return res


def markdown(res: dict) -> str:
    lines = []
    for base, b in res.items():
        lines.append(f"\n#### Base `{base}`: each arm minus the Base arm\n")
        lines.append("| Arm | m6_sub1_calibrated | m6_joint | overall | C1 | C2A | C2B | C3A | C3B | H_top1 | rank-1 flips |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for a, v in b["arms"].items():
            bs = v["boardsim_dev_2_3"]
            cell = lambda k: f"{bs[k][0]:+.5f} {_ci(bs[k][1])}" if bs.get(k) and bs[k][1] else (f"{bs[k][0]:+.5f}" if bs.get(k) else "")
            lines.append(f"| {a} | {cell('m6_sub1_calibrated')} | {cell('m6_joint')} | {cell('overall')} | {cell('C1')} | "
                         f"{cell('C2A')} | {cell('C2B')} | {cell('C3A')} | {cell('C3B')} | {bs['H_top1'][0]:.4f} | "
                         f"{bs['rank1_flips_vs_shipped'][0]} |")
        lines.append("")
        lines.append("| Arm | mode | judge | " + " | ".join(f"{s} ΔNet@25%" for s in SLICES) + " | Enveda+TIMS Cond A harm |")
        lines.append("|---|---|---|" + "---|" * len(SLICES) + "---|")
        for a, v in b["arms"].items():
            for mode in ("noref", "twins"):
                j = v[f"dev04_{mode}"]
                if not j:
                    continue
                cells = [f"{j[s][0]:+.4f} {_ci(j[s][1])}" if j[s][0] is not None else "" for s in SLICES]
                lines.append(f"| {a} | {mode} | {j['verdict']} | " + " | ".join(cells) + f" | {j['cond_a_harm_enveda_tims']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    paths = sys.argv[1:]
    res = summarize(paths)
    print(markdown(res))
    print(json.dumps({b: {a: {"m6_sub1": v["arms"][a]["boardsim_dev_2_3"].get("m6_sub1_calibrated"),
                              "noref": v["arms"][a]["dev04_noref"].get("verdict"), "twins": v["arms"][a]["dev04_twins"].get("verdict")}
                          for a in v["arms"]} for b, v in res.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
