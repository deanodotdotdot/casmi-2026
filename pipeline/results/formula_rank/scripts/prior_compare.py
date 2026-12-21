"""A run of the peaks scorer against the Dalton default on one tier, paired over the same molecules: the pessimistic
recall at k of `llr` and `llr_hits` from both records and the answers' ranks molecule by molecule (pipeline/results/formula_rank/
scorer_rank.md, "A density prior as its own term").

  .venv/bin/python -I pipeline/results/formula_rank/scripts/prior_compare.py --tier 1 --alt w5_prior1 [--results DIR]

Reads <results>/scorer_rank_peaks_t<tier>.{json,csv} and <results>/scorer_rank_peaks_<alt>_t<tier>.{json,csv}
(scorer_rank.py; `read --window 5 --prior 1` writes the tag w5_prior1); writes <results>/prior_compare_<alt>_t<tier>.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path(__file__).resolve().parent
KS = ("1", "2", "5", "10", "20", "50", "100")


def load_paired():
    spec = importlib.util.spec_from_file_location("pi_compare", SCRIPTS / "pi_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.paired


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--alt", required=True, help="the run's tag after scorer_rank_peaks_, e.g. w5_prior1")
    ap.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    a = ap.parse_args()
    res = Path(a.results)
    runs = {"dalton": "", "alt": f"_{a.alt}"}
    summaries = {k: json.loads((res / f"scorer_rank_peaks{t}_t{a.tier}.json").read_text()) for k, t in runs.items()}
    csvs = {k: pd.read_csv(res / f"scorer_rank_peaks{t}_t{a.tier}.csv").set_index("molecule_id") for k, t in runs.items()}
    base, alt = csvs["dalton"], csvs["alt"].reindex(csvs["dalton"].index)
    paired = load_paired()
    out = {"tier": a.tier, "alt": a.alt, "runs": {k: s["record"]["scorer_parameters"] for k, s in summaries.items()},
           "recall_at_k_pessimistic": {}, "paired_alt_against_dalton": {}}
    for col in ("llr", "llr_hits"):
        out["recall_at_k_pessimistic"][col] = {}
        for k, s in summaries.items():
            r = s["rank"]
            out["recall_at_k_pessimistic"][col][k] = {"all": {kk: r["all"][col]["recall_at_k_pessimistic"][kk] for kk in KS},
                                                      "test_like": {kk: r["test_like"][col]["recall_at_k_pessimistic"][kk] for kk in ("1", "10")} if "test_like" in r else None,
                                                      "by_band": {b: {"1": v[col]["recall_at_k_pessimistic"]["1"], "10": v[col]["recall_at_k_pessimistic"]["10"]} for b, v in r["by_band"].items()}}
        out["paired_alt_against_dalton"][col] = paired(base, alt, col)
    path = res / f"prior_compare_{a.alt}_t{a.tier}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"tier {a.tier}: dalton {out['runs']['dalton']}; {a.alt} {out['runs']['alt']}")
    for col in ("llr", "llr_hits"):
        print(f"\n{col}, pessimistic recall at k (test-like first / within 10 in the last row):")
        print("     k | " + " | ".join(f"{k:>8}" for k in runs))
        for kk in KS:
            print(f"  {kk:>4} | " + " | ".join(f"{100 * out['recall_at_k_pessimistic'][col][k]['all'][kk]:7.1f}%" for k in runs))
        tl = {k: out["recall_at_k_pessimistic"][col][k]["test_like"] for k in runs}
        if all(tl.values()):
            print("  test | " + " | ".join(f"{100 * tl[k]['1']:3.0f}/{100 * tl[k]['10']:3.0f}%" for k in runs))
        bb = {k: out["recall_at_k_pessimistic"][col][k]["by_band"] for k in runs}
        print("  by band, first / within 10: " + "  ".join(f"{b}: {100 * bb['dalton'][b]['1']:.0f}/{100 * bb['dalton'][b]['10']:.0f} -> {100 * bb['alt'][b]['1']:.0f}/{100 * bb['alt'][b]['10']:.0f}" for b in bb["dalton"]))
        p = out["paired_alt_against_dalton"][col]
        for name in ("all", "test_like"):
            x = p[name]
            print(f"  {a.alt} vs dalton, {name:>9} n={x['molecules']}: better {x['better']} worse {x['worse']} same {x['same']} | "
                  f"top10 +{x['enter_top10']} -{x['leave_top10']} | first +{x['gain_first']} -{x['lose_first']}")
        print("  by band: " + "  ".join(f"{b}: +{v['better']}/-{v['worse']}" for b, v in p["by_band"].items())
              + f" | answer explained median: better {p['answer_explained_median']['better']:.3f} worse {p['answer_explained_median']['worse']:.3f} same {p['answer_explained_median']['same']:.3f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
