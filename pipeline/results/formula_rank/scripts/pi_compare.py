"""Tier 1 under another PI against the module's: the pessimistic recall at k of `llr` and `llr_hits` from the runs'
records, and the answers' ranks paired over the same molecules (pipeline/results/formula_rank/scorer_rank.md, "PI from the data").

  .venv/bin/python -I pipeline/results/formula_rank/scripts/pi_compare.py [--tier 1] [--pis 0.92,0.86] [--results DIR]

Reads <results>/scorer_rank_peaks_t<tier>.{json,csv} and <results>/scorer_rank_peaks_pi<value>_t<tier>.{json,csv}
(scorer_rank.py, `--pi`); writes <results>/pi_compare_t<tier>.json and prints the tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
KS = ("1", "2", "5", "10", "20", "50", "100")
TEST_LIKE = ("np", "tb")


def paired(base: pd.DataFrame, alt: pd.DataFrame, col: str) -> dict:
    a, b = base[f"{col}_rank_pess"], alt[f"{col}_rank_pess"]
    ok = a.notna() & b.notna()
    out = {}
    for name, m in (("all", ok), ("test_like", ok & base.slice.isin(TEST_LIKE))):
        a_, b_ = a[m], b[m]
        out[name] = {"molecules": int(m.sum()), "better": int((b_ < a_).sum()), "worse": int((b_ > a_).sum()), "same": int((b_ == a_).sum()),
                     "enter_top10": int(((a_ > 10) & (b_ <= 10)).sum()), "leave_top10": int(((a_ <= 10) & (b_ > 10)).sum()),
                     "gain_first": int(((a_ > 1) & (b_ == 1)).sum()), "lose_first": int(((a_ == 1) & (b_ > 1)).sum())}
    d = pd.DataFrame({"band": base.band, "better": b < a, "worse": b > a, "E": base.answer_explained})[ok]
    out["by_band"] = {k: {"better": int(v.better.sum()), "worse": int(v.worse.sum())} for k, v in d.groupby("band")}
    out["answer_explained_median"] = {"better": float(d[d.better].E.median()), "worse": float(d[d.worse].E.median()),
                                      "same": float(d[~d.better & ~d.worse].E.median())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--pis", default="0.92,0.86")
    ap.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    a = ap.parse_args()
    res = Path(a.results)
    runs = {"module": ""} | {p: f"_pi{p}" for p in a.pis.split(",")}
    summaries = {k: json.loads((res / f"scorer_rank_peaks{tag}_t{a.tier}.json").read_text()) for k, tag in runs.items()}
    csvs = {k: pd.read_csv(res / f"scorer_rank_peaks{tag}_t{a.tier}.csv").set_index("molecule_id") for k, tag in runs.items()}
    base = csvs["module"]
    out = {"tier": a.tier, "runs": {k: {"PI": s["record"]["scorer_parameters"]["PI"], "git_commit": s["record"].get("git_commit")} for k, s in summaries.items()},
           "recall_at_k_pessimistic": {}, "paired_against_module": {}}
    for col in ("llr", "llr_hits"):
        out["recall_at_k_pessimistic"][col] = {}
        for k, s in summaries.items():
            r = s["rank"]
            out["recall_at_k_pessimistic"][col][k] = {"all": {kk: r["all"][col]["recall_at_k_pessimistic"][kk] for kk in KS},
                                                      "test_like": {kk: r["test_like"][col]["recall_at_k_pessimistic"][kk] for kk in ("1", "10")}}
        for k in runs:
            if k != "module":
                out["paired_against_module"].setdefault(k, {})[col] = paired(base, csvs[k].reindex(base.index), col)
    (res / f"pi_compare_t{a.tier}.json").write_text(json.dumps(out, indent=1) + "\n")
    names = list(runs)
    print("PI per run: " + ", ".join(f"{k}={out['runs'][k]['PI']}" for k in names))
    for col in ("llr", "llr_hits"):
        print(f"\n{col}, pessimistic recall at k, all tier-{a.tier} molecules (test-like first / within 10 in the last row):")
        print("     k | " + " | ".join(f"{k:>8}" for k in names))
        for kk in KS:
            print(f"  {kk:>4} | " + " | ".join(f"{100 * out['recall_at_k_pessimistic'][col][k]['all'][kk]:7.1f}%" for k in names))
        print("  test | " + " | ".join(f"{100 * out['recall_at_k_pessimistic'][col][k]['test_like']['1']:3.0f}/{100 * out['recall_at_k_pessimistic'][col][k]['test_like']['10']:3.0f}%" for k in names))
    for k, byc in out["paired_against_module"].items():
        for col, p in byc.items():
            for name in ("all", "test_like"):
                x = p[name]
                print(f"{k} vs module, {col:>8}, {name:>9} n={x['molecules']}: better {x['better']} worse {x['worse']} same {x['same']} | "
                      f"top10 +{x['enter_top10']} -{x['leave_top10']} | first +{x['gain_first']} -{x['lose_first']}")
            print(f"   by band: " + "  ".join(f"{b}: +{v['better']}/-{v['worse']}" for b, v in p["by_band"].items())
                  + f" | answer explained median: better {p['answer_explained_median']['better']:.3f} worse {p['answer_explained_median']['worse']:.3f} same {p['answer_explained_median']['same']:.3f}")
    print(f"wrote {res / f'pi_compare_t{a.tier}.json'}")


if __name__ == "__main__":
    main()
