"""The window chance term (`--window 5`) against the module's default Dalton density on one tier: the pessimistic recall at k of
`llr` and `llr_hits` from the two runs' records, the answers' ranks paired over the same molecules, and why the order
moved, read from the per-formula scores (pipeline/results/formula_rank/scorer_rank.md, "The window chance term").

  .venv/bin/python -I pipeline/results/formula_rank/scripts/window_compare.py --tier 1 [--window 5] [--results DIR] [--scores DIR]

Reads <results>/scorer_rank_peaks_t<tier>.{json,csv} and <results>/scorer_rank_peaks_w<window>_t<tier>.{json,csv}
(scorer_rank.py), the per-formula tables <scores>/peaks/tier<tier>/scores.parquet and <scores>/peaks_w<window>/tier<tier>/
scores.parquet; writes <results>/window_compare_t<tier>.json and prints the tables.

The diagnosis, per molecule over the scored formulas (the sampled molecules over their sample):
  spread        the answer's `llr_hits` minus the median wrong formula's, and minus the best wrong formula's, under
                each model: how far the hit term separates the answer from the table;
  sparseness    the answer's percentile among its table's formulas by the pair count before the fragment bounds,
                prod over the hetero elements of (count + 1) times (C + 1): where the answer sits in the formula
                density the Dalton model prices;
  density rank  the Spearman correlation, within the molecule, between that pair count and the change in `llr_hits`
                from the Dalton to the window model: positive when the window model lifts the dense formulas;
  the winners   for the molecules the answer leads under one model and not the other, the leading wrong formula's
                pair count relative to the answer's and whether it explains at least as much of the spectra.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # -I drops the working directory; the repository's modules
KS = ("1", "2", "5", "10", "20", "50", "100")
MIN_FORMULAS = 20  # molecules with fewer scored formulas are left out of the within-molecule correlation


def load_paired():
    spec = importlib.util.spec_from_file_location("pi_compare", SCRIPTS / "pi_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.paired


def pair_count(keys: np.ndarray) -> np.ndarray:
    """prod over the hetero elements of (count + 1) times (C + 1): the (hetero vector, carbon) pairs before the bounds."""
    from pipeline.formula.rules import ELEMENTS, unpack_keys
    counts = unpack_keys(keys).astype(np.float64)
    cols = [j for j, e in enumerate(ELEMENTS) if e != "H"]
    return np.prod(counts[:, cols] + 1.0, axis=1)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def diagnosis(base: pd.DataFrame, alt: pd.DataFrame, ranks: pd.DataFrame, tag: str) -> dict:
    """base/alt: the per-formula scores under the Dalton and the window model, same rows; ranks: the per-molecule
    records of both runs joined on molecule_id (columns llr_rank_pess and llr_rank_pess<tag>)."""
    j = base.merge(alt[["molecule_id", "formula_key", "llr_hits", "llr"]], on=["molecule_id", "formula_key"], how="inner", suffixes=("", "_w"))
    assert len(j) == len(base) == len(alt), (len(j), len(base), len(alt))  # the same rows under both models, whatever the task order
    d = pd.DataFrame({"mid": j.molecule_id.to_numpy(), "ans": j.is_answer.to_numpy(), "pairs": pair_count(j.formula_key.to_numpy()),
                      "E": j.explained.to_numpy(), "h1": j.llr_hits.to_numpy(), "h2": j.llr_hits_w.to_numpy(),
                      "l1": j.llr.to_numpy(), "l2": j.llr_w.to_numpy()})
    d = d[np.isfinite(d.h1) & np.isfinite(d.h2)]
    spread = {"median_wrong": {"dalton": [], "window": []}, "best_wrong": {"dalton": [], "window": []}}
    sparse_pct, rho, n_mol = [], [], 0
    winners = {"lost_under_window": [], "lost_under_dalton": []}
    lost_w = set(ranks.index[(ranks.llr_rank_pess == 1) & (ranks[f"llr_rank_pess{tag}"] > 1)])
    lost_d = set(ranks.index[(ranks.llr_rank_pess > 1) & (ranks[f"llr_rank_pess{tag}"] == 1)])
    for mid, g in d.groupby("mid", sort=False):
        a = g[g.ans]
        if len(a) != 1:
            continue
        w = g[~g.ans]
        if len(w) == 0:
            continue
        n_mol += 1
        a = a.iloc[0]
        for key, col in (("dalton", "h1"), ("window", "h2")):
            spread["median_wrong"][key].append(a[col] - w[col].median())
            spread["best_wrong"][key].append(a[col] - w[col].max())
        sparse_pct.append(float((g.pairs < a.pairs).mean()))
        if len(g) >= MIN_FORMULAS:
            rho.append(spearman(g.pairs.to_numpy(), (g.h2 - g.h1).to_numpy()))
        for name, lost, col in (("lost_under_window", lost_w, "l2"), ("lost_under_dalton", lost_d, "l1")):
            if mid in lost:
                top = w.loc[w[col].idxmax()]
                winners[name].append({"pairs_ratio": float(top.pairs / a.pairs), "explains_at_least": bool(top.E >= a.E - 1e-9),
                                      "winner_E": float(top.E), "answer_E": float(a.E)})
    q = lambda x: {"p10": float(np.nanpercentile(x, 10)), "median": float(np.nanmedian(x)), "p90": float(np.nanpercentile(x, 90))} if len(x) else None
    out = {"molecules": n_mol,
           "spread_llr_hits": {k: {m: q(np.array(v)) for m, v in s.items()} for k, s in spread.items()},
           "answer_pair_count_percentile": q(np.array(sparse_pct)),
           "answer_in_sparsest_quarter": float(np.mean(np.array(sparse_pct) <= 0.25)),
           "spearman_pairs_vs_llr_hits_change": {"molecules": len(rho), **(q(np.array(rho)) or {}), "share_positive": float(np.nanmean(np.array(rho) > 0))},
           "winners": {}}
    for name, rows in winners.items():
        if rows:
            r = np.array([x["pairs_ratio"] for x in rows])
            out["winners"][name] = {"molecules": len(rows), "pairs_ratio": q(r), "share_denser_than_answer": float(np.mean(r > 1)),
                                    "share_explains_at_least_answer": float(np.mean([x["explains_at_least"] for x in rows]))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--window", default="5")
    ap.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    ap.add_argument("--scores", default=str(ROOT / "build" / "formula" / "scores"))
    a = ap.parse_args()
    res, sc = Path(a.results), Path(a.scores)
    tag = f"_w{float(a.window):g}"
    runs = {"dalton": "", "window": tag}
    summaries = {k: json.loads((res / f"scorer_rank_peaks{t}_t{a.tier}.json").read_text()) for k, t in runs.items()}
    csvs = {k: pd.read_csv(res / f"scorer_rank_peaks{t}_t{a.tier}.csv").set_index("molecule_id") for k, t in runs.items()}
    base, alt = csvs["dalton"], csvs["window"].reindex(csvs["dalton"].index)
    out = {"tier": a.tier, "window": float(a.window),
           "runs": {k: {"parameters": s["record"]["scorer_parameters"], "git_commit": s["record"].get("git_commit"),
                        "seconds_wall": s["record"]["seconds_wall"], "seconds_cpu": s["record"]["seconds_cpu"]} for k, s in summaries.items()},
           "recall_at_k_pessimistic": {}, "top1_within10_by_band": {}, "paired_window_against_dalton": {}}
    paired = load_paired()
    for col in ("llr", "llr_hits"):
        out["recall_at_k_pessimistic"][col] = {}
        out["top1_within10_by_band"][col] = {}
        for k, s in summaries.items():
            r = s["rank"]
            out["recall_at_k_pessimistic"][col][k] = {"all": {kk: r["all"][col]["recall_at_k_pessimistic"][kk] for kk in KS},
                                                      "test_like": {kk: r["test_like"][col]["recall_at_k_pessimistic"][kk] for kk in ("1", "10")} if "test_like" in r else None}
            out["top1_within10_by_band"][col][k] = {b: {"top1": v[col]["recall_at_k_pessimistic"]["1"], "within10": v[col]["recall_at_k_pessimistic"]["10"], "molecules": v["molecules"]}
                                                     for b, v in r["by_band"].items()}
        out["paired_window_against_dalton"][col] = paired(base, alt, col)
    scores = {k: pd.read_parquet(sc / f"peaks{t}" / f"tier{a.tier}" / "scores.parquet") for k, t in runs.items()}
    ranks = base[["llr_rank_pess"]].join(alt[["llr_rank_pess"]], rsuffix=tag)
    out["diagnosis"] = diagnosis(scores["dalton"], scores["window"], ranks, tag)
    (res / f"window_compare_t{a.tier}.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"tier {a.tier}: " + "; ".join(f"{k}: {out['runs'][k]['parameters']}" for k in runs))
    for col in ("llr", "llr_hits"):
        print(f"\n{col}, pessimistic recall at k (test-like first / within 10 in the last row):")
        print("     k | " + " | ".join(f"{k:>8}" for k in runs))
        for kk in KS:
            print(f"  {kk:>4} | " + " | ".join(f"{100 * out['recall_at_k_pessimistic'][col][k]['all'][kk]:7.1f}%" for k in runs))
        tl = {k: out["recall_at_k_pessimistic"][col][k]["test_like"] for k in runs}
        if all(tl.values()):
            print("  test | " + " | ".join(f"{100 * tl[k]['1']:3.0f}/{100 * tl[k]['10']:3.0f}%" for k in runs))
        print(f"  by band, first / within 10: " + "  ".join(
            f"{b}: {100 * out['top1_within10_by_band'][col]['dalton'][b]['top1']:.0f}/{100 * out['top1_within10_by_band'][col]['dalton'][b]['within10']:.0f} -> "
            f"{100 * out['top1_within10_by_band'][col]['window'][b]['top1']:.0f}/{100 * out['top1_within10_by_band'][col]['window'][b]['within10']:.0f}"
            for b in out["top1_within10_by_band"][col]["dalton"]))
        p = out["paired_window_against_dalton"][col]
        for name in ("all", "test_like"):
            x = p[name]
            print(f"  window vs dalton, {name:>9} n={x['molecules']}: better {x['better']} worse {x['worse']} same {x['same']} | "
                  f"top10 +{x['enter_top10']} -{x['leave_top10']} | first +{x['gain_first']} -{x['lose_first']}")
        print(f"  by band: " + "  ".join(f"{b}: +{v['better']}/-{v['worse']}" for b, v in p["by_band"].items())
              + f" | answer explained median: better {p['answer_explained_median']['better']:.3f} worse {p['answer_explained_median']['worse']:.3f} same {p['answer_explained_median']['same']:.3f}")
    dg = out["diagnosis"]
    print(f"\ndiagnosis over {dg['molecules']} molecules with the answer and a wrong formula scored:")
    for k, s in dg["spread_llr_hits"].items():
        print(f"  answer's llr_hits minus the {k.replace('_', ' ')} formula's: dalton median {s['dalton']['median']:.3f} (p10 {s['dalton']['p10']:.3f}, p90 {s['dalton']['p90']:.3f}); "
              f"window median {s['window']['median']:.3f} (p10 {s['window']['p10']:.3f}, p90 {s['window']['p90']:.3f})")
    sp = dg["answer_pair_count_percentile"]
    print(f"  the answer's percentile by pair count in its table: median {sp['median']:.2f} (p10 {sp['p10']:.2f}, p90 {sp['p90']:.2f}); in the sparsest quarter for {100 * dg['answer_in_sparsest_quarter']:.0f}%")
    r = dg["spearman_pairs_vs_llr_hits_change"]
    print(f"  Spearman(pair count, llr_hits window - dalton) within the molecule, {r['molecules']} molecules of >= {MIN_FORMULAS} formulas: median {r['median']:.2f} (p10 {r['p10']:.2f}, p90 {r['p90']:.2f}), positive for {100 * r['share_positive']:.0f}%")
    for name, w in dg["winners"].items():
        print(f"  {name.replace('_', ' ')} ({w['molecules']} molecules): the leading wrong formula's pair count / the answer's median {w['pairs_ratio']['median']:.2f} "
              f"(p10 {w['pairs_ratio']['p10']:.2f}, p90 {w['pairs_ratio']['p90']:.2f}), denser for {100 * w['share_denser_than_answer']:.0f}%, explains at least as much for {100 * w['share_explains_at_least_answer']:.0f}%")
    print(f"wrote {res / f'window_compare_t{a.tier}.json'}")


if __name__ == "__main__":
    main()
