"""The pre-registered single-column decisions of results/rankers/frag3/README.md applied to rankers/frag3/explore.py's
record: per improvement the deciding readings (the within-group AUC on tier 2 class 2, fitted columns out of fold) against
frag2's corresponding column, the hard pairs and the top-5 AUC beside them, and the verdict.

  .venv/bin/python -I rankers/frag3/decide.py --explore results/rankers/frag3/explore_t2.json --out results/rankers/frag3/decisions.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import dump  # noqa: E402

MEASURES = (("weighted", "frag2_weighted"), ("precision", "frag2_precision"), ("cover_w", "frag2_cover_w"))
C_SETTINGS = ("c_depth3", "c_rda", "c_rda_depth3", "c_all", "c_all_w1")
ADDUCT_RULES = {"[M+NH4]+": ("d_mh", "d_nh4carrier", "d_mh_nh4carrier"), "[M+Na]+": ("na_metal", "na_proton"), "[M+K]+": ("k_metal", "k_proton")}


def cell(r: dict) -> dict:
    return {k: r.get(k) for k in ("auc_within", "auc_top5", "hard_pairs_prefers_answer", "hard_pairs_prefers_rival", "within_formula_mrr",
                                  "near_miss_prefers_answer", "near_miss_prefers_s5")}


def fragment_rule(ex: dict, names, subset: str) -> dict:
    """The best of `names` by the mean AUC of the three measures, and whether at least two of its three beat frag2's on
    the same molecules."""
    ref = ex["frag2"][subset]
    rows = {}
    for nm in names:
        r = ex["settings"][nm]["reading"]
        aucs = {m: r[f"frag3_{m}"]["auc_within"] for m, _ in MEASURES}
        rows[nm] = {"auc": aucs, "mean_auc": round(sum(aucs.values()) / 3, 4),
                    "above_frag2": {m: aucs[m] > ref[f2]["auc_within"] for m, f2 in MEASURES},
                    "readings": {m: cell(r[f"frag3_{m}"]) for m, _ in (*MEASURES, ("explained", ""), ("ring_cover", ""))}}
        rows[nm]["passes"] = sum(rows[nm]["above_frag2"].values()) >= 2
    best = max(names, key=lambda n: rows[n]["mean_auc"])
    return {"molecules": subset, "frag2": {f2: cell(ref[f2]) for _, f2 in MEASURES} | {"frag2_explained": cell(ref["frag2_explained"])},
            "settings": rows, "chosen": best, "kept": rows[best]["passes"]}


def decide(ex: dict) -> dict:
    L = ex["losses"]["reading"]
    out = {"explore_commit": ex["git_commit"], "frag2_table_reproduced": ex["losses"]["frag2_table_reproduced"],
           "k123_reproduces_frag2": ex["settings"]["k123"]["reading"].get("reproduces_frag2")}
    a = {c: cell(L[c]) for c in ("frag2_loss_nb_oof", "frag3_loss_nb_oof", "frag2_loss_nb_insample", "frag3_loss_nb_insample", "frag3_loss_nb_whole_oof")}
    a_kept = L["frag3_loss_nb_oof"]["auc_within"] > L["frag2_loss_nb_oof"]["auc_within"]
    out["a"] = {"readings": a, "rule": "frag3_loss_nb_oof AUC > frag2_loss_nb_oof AUC", "kept": a_kept}
    part, comb = ("frag3_loss_nb_oof", "frag3_lossall_nb_oof") if a_kept else ("frag3_loss_nb_whole_oof", "frag3_lossall_nb_whole_oof")
    b = {c: cell(L[c]) for c in (part, comb, "frag3_pair_nb_oof", "frag3_pair_nb_whole_oof", "frag3_pair_nb_insample", "frag3_pair_loss")}
    out["b"] = {"readings": b, "rule": f"{comb} AUC > {part} AUC", "kept": L[comb]["auc_within"] > L[part]["auc_within"]}
    out["c"] = fragment_rule(ex, C_SETTINGS, "all")
    out["d"] = {ad: fragment_rule(ex, names, ad) for ad, names in ADDUCT_RULES.items()}
    out["kept"] = {"a": out["a"]["kept"], "b": out["b"]["kept"], "c": out["c"]["kept"], **{f"d {ad}": v["kept"] for ad, v in out["d"].items()}}
    return out


def fmt(c: dict) -> str:
    hp = f"{c['hard_pairs_prefers_answer']:.3f} / {c['hard_pairs_prefers_rival']:.3f}" if c.get("hard_pairs_prefers_answer") is not None else ""
    return f"{c['auc_within']:.4f} | {c['auc_top5']:.4f} | {hp} | {c['within_formula_mrr']:.4f}"


def markdown(doc: dict) -> str:
    L = [f"# frag3's single-column decisions (rankers/frag3/decide.py on {doc['explore']})", "",
         "Tier 2 class 2, S4's first 100. Columns: within-group AUC (deciding) | AUC against the first 5 rivals | hard pairs: "
         "prefers the answer / the rival | within-formula MRR.", "",
         f"frag2's shipped loss table reproduced by the whole-group fit: {doc['frag2_table_reproduced']}; frag3's path with frag2's "
         f"fragments and rules reproduces frag2's columns: {doc['k123_reproduces_frag2']}.", "",
         "## (a) and (b), out of fold unless named", "", "| column | AUC | AUC top 5 | hard pairs | within-formula MRR |", "|---|---|---|---|---|"]
    for k in ("a", "b"):
        for c, v in doc[k]["readings"].items():
            L.append(f"| {c} | {fmt(v)} |")
    L += ["", f"(a): {doc['a']['rule']}: **{'kept' if doc['a']['kept'] else 'dropped'}**. (b): {doc['b']['rule']}: **{'kept' if doc['b']['kept'] else 'dropped'}**.", ""]

    def block(title, r):
        out = [f"## {title} ({r['molecules']})", "", "| setting | weighted | precision | cover_w | mean | explained | ring_cover | 2 of 3 above frag2 |", "|---|---|---|---|---|---|---|---|"]
        f2 = r["frag2"]
        out.append(f"| frag2 | {f2['frag2_weighted']['auc_within']:.4f} | {f2['frag2_precision']['auc_within']:.4f} | {f2['frag2_cover_w']['auc_within']:.4f} | "
                   f"{(f2['frag2_weighted']['auc_within'] + f2['frag2_precision']['auc_within'] + f2['frag2_cover_w']['auc_within']) / 3:.4f} | "
                   f"{f2['frag2_explained']['auc_within']:.4f} | | |")
        for n, v in r["settings"].items():
            out.append(f"| {n}{' (chosen)' if n == r['chosen'] else ''} | {v['auc']['weighted']:.4f} | {v['auc']['precision']:.4f} | {v['auc']['cover_w']:.4f} | "
                       f"{v['mean_auc']:.4f} | {v['readings']['explained']['auc_within']:.4f} | {v['readings']['ring_cover']['auc_within']:.4f} | {'yes' if v['passes'] else 'no'} |")
        hp = r["settings"][r["chosen"]]["readings"]
        out += ["", "Hard pairs of the chosen setting (prefers the answer / the rival): " + ", ".join(
            f"{m} {hp[m]['hard_pairs_prefers_answer']:.3f} / {hp[m]['hard_pairs_prefers_rival']:.3f}" for m in ("weighted", "precision", "cover_w"))
            + "; frag2: " + ", ".join(f"{m} {f2['frag2_' + m]['hard_pairs_prefers_answer']:.3f} / {f2['frag2_' + m]['hard_pairs_prefers_rival']:.3f}"
                                      for m in ("weighted", "precision", "cover_w")) + ".",
            "", f"Chosen {r['chosen']}: **{'kept' if r['kept'] else 'dropped'}**.", ""]
        return out
    L += block("(c) the ring fragments", doc["c"])
    for ad, r in doc["d"].items():
        L += block(f"(d) {ad}", r)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--explore", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doc = decide(json.loads(Path(a.explore).read_text()))
    doc["explore"] = a.explore
    dump(doc, Path(a.out))
    Path(a.out).with_suffix(".md").write_text(markdown(doc))
    print(json.dumps(doc["kept"], indent=1))
    for k in ("a", "b"):
        print(k, doc[k]["rule"], {c: v["auc_within"] for c, v in doc[k]["readings"].items()})
    print("c chosen", doc["c"]["chosen"], {n: (v["mean_auc"], v["auc"]) for n, v in doc["c"]["settings"].items()})
    for ad, v in doc["d"].items():
        print("d", ad, v["chosen"], {n: (s["mean_auc"], s["auc"]) for n, s in v["settings"].items()}, {k: x["auc_within"] for k, x in v["frag2"].items()})


if __name__ == "__main__":
    main()
