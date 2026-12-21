"""Print the per-arm tables of s0_anadiff_report.json (no rank metric): ΔNLL_⊥ over B_full / B_spec per dataset,
standalone % of log K, 1 - R²_nl, purity controls, knockoffs, gate.

  .venv/bin/python -I pipeline/results/orth_s1b_anadiff/make_tables.py [report.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def f(x, nd=4):
    return "—" if x is None else f"{x:+.{nd}f}"


def ci(e, nd=4):
    return f"{f(e['point'], nd)} [{f(e['lo'], nd)}, {f(e['hi'], nd)}]"


def arm_rows(r: dict) -> dict:
    out = {}
    sig = dict(r.get("signals", {}))
    sig.update(r.get("cross_set_control", {}).get("signals", {}))  # the _xset control arms (outside the Holm family)
    for name, s in sig.items():
        ac = s["axis_c"]
        bf = ac["B_full|native|S"]["union"]["population"]
        bfr = ac["B_full|rank_normal|S"]["union"]["population"]
        bs = ac["B_spec|native|S"]["union"]["population"]
        st = s["axis_a"]["standalone_oof_same_formula"]["native"]
        p3 = s["axis_a"]["p3_purity"]
        p1s = ac.get("B_full|native|S_star", {}).get("union", {}).get("population", {}).get("np_eq")
        tw = s["axis_a"]["p2_twin_swap"]["per_dataset"].get("public_np_0_4", {})
        out[name] = {
            "b_full_np_eq": bf["np_eq"], "b_full_rank_normal_np_eq": bfr["np_eq"], "b_spec_np_eq": bs["np_eq"],
            "b_full_enveda": bf.get("enveda_0_4"), "b_full_public_np": bf.get("public_np_0_4"), "b_full_gnps": bf.get("gnps_0_4"),
            "b_full_timsbench": bf.get("timsbench"),
            "b_spec_enveda": bs.get("enveda_0_4"), "b_spec_public_np": bs.get("public_np_0_4"), "b_spec_gnps": bs.get("gnps_0_4"),
            "b_spec_timsbench": bs.get("timsbench"),
            "standalone_pct_log_k": {k: v.get("pct_log_k") for k, v in st.items() if isinstance(v, dict)},
            "one_minus_r2_nl_b_full": s.get("axis_b", {}).get("one_minus_r2_nl_B_full"),
            "one_minus_r2_nl_b_neural": s.get("axis_b", {}).get("one_minus_r2_nl_B_neural"),
            "p1_s_star_b_full_np_eq": p1s, "p1_paired_s_minus_null": ac.get("p1_paired_dnll_S_minus_S_null"),
            "p2_public_np": tw, "p3_blind": p3["spectrum_blind"], "p3_stereo": p3["stereo_invariance"],
            "knockoff": {k: ac["knockoff"].get(k) for k in ("q95", "signal_np_eq_dnll", "pass")},
            "gate": s["gate_stage0"], "oof_blind_max_abs": s.get("oof_blind_max_abs"),
            "weights_nonneg": s.get("combiner", {}).get("all_weights_nonneg"),
        }
    return out


def main() -> None:
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "s0_anadiff_report.json"
    r = json.loads(p.read_text())
    rows = arm_rows(r)
    print("| Arm | B_full NP_eq native | B_full NP_eq rank-normal | B_spec NP_eq | Enveda (B_full) | Public NP (B_full) | GNPS (B_full) | TIMS Bench (B_full) | knockoff q95 / pass | go |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n, x in rows.items():
        k = x["knockoff"]
        print(f"| {n} | {ci(x['b_full_np_eq'])} | {ci(x['b_full_rank_normal_np_eq'])} | {ci(x['b_spec_np_eq'])} | "
              f"{ci(x['b_full_enveda'])} | {ci(x['b_full_public_np'])} | {ci(x['b_full_gnps'])} | {ci(x['b_full_timsbench'])} | "
              f"{k['q95']:.4f} / {'yes' if k['pass'] else 'no'} | {'yes' if x['gate']['go'] else 'no'} |")
    print()
    print("| Arm | standalone % log K (Enveda / Public NP / GNPS / TIMS) | 1-R²_nl B_full / B_neural | P1 S* B_full NP_eq | P2 Public NP mean T (supported) | P3 blind AUC | P3 stereo max | purity |")
    print("|---|---|---|---|---|---|---|---|")
    for n, x in rows.items():
        s = x["standalone_pct_log_k"]
        r2b, r2n = x["one_minus_r2_nl_b_full"], x["one_minus_r2_nl_b_neural"]
        r2b = r2b.get("one_minus_r2_nl", r2b) if isinstance(r2b, dict) else r2b
        r2n = r2n.get("one_minus_r2_nl", r2n) if isinstance(r2n, dict) else r2n
        tw = x["p2_public_np"]
        bl = x["p3_blind"]["auc"]
        print(f"| {n} | {100 * s.get('enveda_0_4', 0):.1f} / {100 * s.get('public_np_0_4', 0):.1f} / {100 * s.get('gnps_0_4', 0):.1f} / "
              f"{100 * s.get('timsbench', 0):.1f} | {r2b} / {r2n} | {ci(x['p1_s_star_b_full_np_eq']) if x['p1_s_star_b_full_np_eq'] else '—'} | "
              f"{f(tw.get('mean_T'), 3)} [{f(tw.get('lo'), 3)}, {f(tw.get('hi'), 3)}] n={tw.get('n_pairs_supported')} {tw.get('status')} | "
              f"{bl.get('auc_pair_weighted')} | {x['p3_stereo']['max_abs_diff']} | {x['gate']['purity']} |")
    print(json.dumps({n: {k: v for k, v in x.items() if k in ('one_minus_r2_nl_b_full', 'one_minus_r2_nl_b_neural')} for n, x in rows.items()}, indent=1)[:3000])


if __name__ == "__main__":
    main()
