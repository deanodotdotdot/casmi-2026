"""The README tables of the tree re-ranker (results/merge/README.md, "The tree re-ranker and the fragmentation feature")
from results/merge/reranker.json, and the end-to-end reading of merge_rerank (benchmark/baselines.py's run) next to the
tables' reading: `.venv/bin/python -I benchmark/merge_rerank.py --tables` and `--end-to-end`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

CONDITIONS = ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")
MIX_COLUMNS = ("20/40/40", "even", "50/30/20", "60/40/0")


def f3(x) -> str:
    return f"{x:.3f}"


def f4(x) -> str:
    return f"{x:.4f}"


def fci(v: dict, nd: int = 3) -> str:
    return f"{v['mrr']:.{nd}f} [{v['ci95'][0]:.{nd}f}, {v['ci95'][1]:.{nd}f}]" if "ci95" in v else f"{v['mrr']:.{nd}f}"


def fd(v: dict, nd: int = 3) -> str:
    return f"{v['difference']:+.{nd}f} [{v['ci95'][0]:+.{nd}f}, {v['ci95'][1]:+.{nd}f}]"


def tables(doc: dict) -> str:
    L = []
    fr = doc["fragments"]
    L.append("**The fragmentation feature's cost** (benchmark/rerank_features.py, this laptop):\n")
    L.append("| tier | (molecule, candidate) pairs | unique candidates | fragmented in this build | seconds on the processes | ms per candidate per process |")
    L.append("|---|---|---|---|---|---|")
    for t, c in fr["cost"].items():
        L.append(f"| {t[1:]} | {c['candidates']:,} | {c['unique_keys']:,} | {c['fragmented_now']:,} | {c['fragment_seconds']} on {c['processes']} | "
                 f"{c.get('ms_per_candidate_per_process', '-')} |")
    L.append("")
    L.append("**The fragment check alone** (class 2: S4's first 100 re-ordered by one key, ties by S4's position; MRR@25 with the 95 % interval; "
             "paired against a seeded random order of the same 100 and against the ranker's score alone):\n")
    L.append("| order | t1 class 2 | t1 − random | t1 − ranker alone | t2 class 2 | t2 − random | t2 − ranker alone |")
    L.append("|---|---|---|---|---|---|---|")
    for name in fr["alone"]["t1"]["orders"]:
        a, b = fr["alone"]["t1"]["orders"][name], fr["alone"]["t2"]["orders"][name]
        L.append(f"| {name} | {fci(a)} | {fd(a['vs_random'])} | {fd(a['vs_ranker'])} | {fci(b)} | {fd(b['vs_random'])} | {fd(b['vs_ranker'])} |")
    L.append("")
    L.append("The feature's distribution on class 2 (answers against the other rows of S4's first 100; the last column: within each molecule with an "
             "answer row, the share of its other rows the answer beats, ties counting a half):\n")
    L.append("| tier | feature | answers: n, mean, quartiles | non-answers: n, mean, quartiles | answer wins within its molecule (molecules) |")
    L.append("|---|---|---|---|---|")
    for t in ("t1", "t2"):
        for f, d in fr["alone"][t]["distribution"].items():
            a, n = d["answers"], d["non-answers"]
            L.append(f"| {t[1:]} | {f} | {a['n']:,}, {a['mean']:.3f}, {' / '.join(f3(q) for q in a['quartiles'])} | "
                     f"{n['n']:,}, {n['mean']:.3f}, {' / '.join(f3(q) for q in n['quartiles'])} | {d['answer_wins_within_molecule']:.3f} ({d['molecules_with_answer']:,}) |")
    L.append("")
    cv = doc["cv"]
    L.append("**Tier 2, grouped cross-validation** (5-fold GroupKFold over molecules; every molecule scored by the fold that did not train on it; the "
             "mixes with class 3 as 0). S4 on the same tables: " + ", ".join(f"{c} {cv['S4']['conditions'][c]['mrr']:.4f}" for c in ("class1", "class2"))
             + f", 20/40/40 {cv['S4']['mixes']['20/40/40']['mrr']:.4f}, even {cv['S4']['mixes']['even']['mrr']:.4f}.\n")
    L.append("| objective | weighting | max_depth | min_child_weight | rounds by fold | A: class1 | A: class2 | A: 20/40/40 | A: even | B: class1 | B: class2 | B: 20/40/40 | B: even |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    ch = cv["choice"]
    for r in cv["grid"]:
        mark = lambda v: " (chosen)" if (r["objective"], r["weighting"], r["setting"]["max_depth"], r["setting"]["min_child_weight"], v) == (ch["objective"], ch["weighting"], ch["max_depth"], ch["min_child_weight"], ch["variant"]) else ""  # noqa: E731
        cells = []
        for v in ("A", "B"):
            x = r["variants"][v]
            cells += [f4(x["conditions"]["class1"]["mrr"]), f4(x["conditions"]["class2"]["mrr"]), f4(x["mixes"]["20/40/40"]["mrr"]) + mark(v), f4(x["mixes"]["even"]["mrr"])]
        L.append(f"| {r['objective']} | {r['weighting']} | {r['setting']['max_depth']} | {r['setting']['min_child_weight']} | {', '.join(map(str, r['n_iter_by_fold']))} | " + " | ".join(cells) + " |")
    L.append("")
    m = doc["model"]
    jc = m["json_check"]
    L.append(f"The chosen model: XGBoost {m['xgboost']}, {m['objective']}, weighting {m['weighting']}, max_depth {m['setting']['max_depth']}, "
             f"min_child_weight {m['setting']['min_child_weight']}, variant {m['variant']}; refit on all of tier 2 ({m['training_rows']:,} rows, "
             f"{m['training_molecules']:,} molecules) with {m['n_rounds']} rounds (the best round on the grouped validation split); our JSON export read "
             f"with numpy against XGBoost's predict on the {jc['rows']:,} tier-1 rows: max |margin difference| {jc['max_abs_difference_margin']:.1e}"
             + (f", max |probability difference| {jc['max_abs_difference_proba']:.1e}" if "max_abs_difference_proba" in jc else "") + ".\n")
    if "sklearn_reference" in doc:
        r = doc["sklearn_reference"]
        L.append(f"The scikit-learn reference (the brief's first model, HistGradientBoostingClassifier {r['sklearn']}, {r['weighting']}, max_depth "
                 f"{r['setting']['max_depth']}, min_samples_leaf {r['setting']['min_samples_leaf']}, variant {r['variant']}): tier 2 out of fold 20/40/40 "
                 f"{r['t2_cv']['mixes']['20/40/40']['mrr']:.4f}; tier 1 20/40/40 {fci(r['t1']['S5']['mixes']['20/40/40'], 4)}, S5 − S4 "
                 f"{fd(r['t1']['S5 - S4']['20/40/40'], 4)}; re-tiered would-be A {fd(r['t1']['retier']['would_be_A']['S5 - S4'], 4)}, would-be B "
                 f"{fd(r['t1']['retier']['would_be_B']['S5 - S4'], 4)}.\n")
    for title, key in (("Tier 1, plain", "t1"), ("Tier 2, out of fold", "t2_cv")):
        r = doc[key]
        L.append(f"**{title}** (MRR@25 with the 95 % interval; S5 at the chosen model and variant, S4 the tables' merge_prior, S0 the end-to-end merge):\n")
        L.append("| method | " + " | ".join(CONDITIONS) + " | " + " | ".join(MIX_COLUMNS) + " |")
        L.append("|---|" + "---|" * (len(CONDITIONS) + len(MIX_COLUMNS)))
        for name in ("S5", "S4", "S0"):
            x = r[name]
            L.append(f"| {name} | " + " | ".join(fci(x["conditions"][c]) for c in CONDITIONS) + " | " + " | ".join(fci(x["mixes"][k]) for k in MIX_COLUMNS) + " |")
        for name in ("S5 - S4", "S5 - S0"):
            x = r[name]
            L.append(f"| {name.replace('-', '−')}, paired | " + " | ".join(fd(x[c]) for c in CONDITIONS) + " | " + " | ".join(fd(x[k]) for k in MIX_COLUMNS) + " |")
        L.append("")
    t1 = doc["t1"]
    L.append("Tier 1, the np slice and the biology-linked subset:\n")
    L.append("| subset | n | S5 class1 | S4 class1 | S5 class2 | S4 class2 | S5 20/40/40 | S4 20/40/40 | S5 − S4 class2 | S5 − S4 20/40/40 | S5 − S0 20/40/40 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for g, x in t1["subsets"].items():
        L.append(f"| {g} | {x['S5']['n']} | {f3(x['S5']['conditions']['class1']['mrr'])} | {f3(x['S4']['conditions']['class1']['mrr'])} | "
                 f"{f3(x['S5']['conditions']['class2']['mrr'])} | {f3(x['S4']['conditions']['class2']['mrr'])} | {fci(x['S5']['mixes']['20/40/40'])} | "
                 f"{fci(x['S4']['mixes']['20/40/40'])} | {fd(x['S5 - S4']['class2'])} | {fd(x['S5 - S4']['20/40/40'])} | {fd(x['S5 - S0']['20/40/40'])} |")
    L.append("")
    rt = t1["retier"]
    L.append("Tier 1 re-tiered, class 2 (the would-be-B molecules' answers out of tier A: tier-B rows within 5 ppm, score times 0.6, as "
             "benchmark/merge_tierb.py reads them; the would-be-A molecules are unchanged):\n")
    L.append("| group | n | S5 | S4 | S5 − S4, paired | plain (answers as tier-A rows): S5 / S4 |")
    L.append("|---|---|---|---|---|---|")
    L.append(f"| would-be A | {rt['would_be_A']['n']:,} | {f4(rt['would_be_A']['S5'])} | {f4(rt['would_be_A']['S4'])} | {fd(rt['would_be_A']['S5 - S4'], 4)} | - |")
    L.append(f"| would-be B | {rt['would_be_B']['n']:,} | {f4(rt['would_be_B']['S5'])} | {f4(rt['would_be_B']['S4'])} | {fd(rt['would_be_B']['S5 - S4'], 4)} | "
             f"{f4(rt['plain_would_be_B']['S5'])} / {f4(rt['plain_would_be_B']['S4'])} |")
    L.append("")
    L.append("The other variant at the chosen model (no intervals): " + "; ".join(
        f"variant {v}: tier 1 20/40/40 {x['mixes']['20/40/40']['mrr']:.4f}, class2 {x['conditions']['class2']['mrr']:.4f}" for v, x in t1["other_variant"].items())
        + "; " + "; ".join(f"tier 2 out of fold 20/40/40 {x['mixes']['20/40/40']['mrr']:.4f}" for v, x in doc["t2_cv"]["other_variant"].items()) + ".\n")
    L.append("**Permutation importances** on tier 1 (the chosen model; one feature shuffled across the class1 and class2 rows, the drop of the 20/40/40 "
             "mix and the rise of the weighted log-loss, the mean of 3 seeds), the top ten:\n")
    L.append("| feature | 20/40/40 drop (sd) | log-loss rise |")
    L.append("|---|---|---|")
    for d in doc["importances"][:10]:
        L.append(f"| {d['feature']} | {d['mix_drop']:+.4f} ({d['mix_drop_sd']:.4f}) | {d['logloss_rise']:+.5f} |")
    L.append("")
    L.append("**Ablations** (the chosen setting and variant, refit without or with the features named; tier 2 out of fold, tier 1 from the model refit "
             "on tier 2; paired against S5):\n")
    L.append("| model | t2 20/40/40 | t2 − S5 | t1 20/40/40 | t1 − S5 | t1 − S4 | t1 np 20/40/40 − S4 | re-tiered would-be A − S4 | re-tiered would-be B − S4 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    L.append(f"| S5 | {f4(doc['t2_cv']['S5']['mixes']['20/40/40']['mrr'])} | - | {f4(t1['S5']['mixes']['20/40/40']['mrr'])} | - | {fd(t1['S5 - S4']['20/40/40'])} | "
             f"{fd(t1['subsets']['np']['S5 - S4']['20/40/40'])} | {fd(rt['would_be_A']['S5 - S4'])} | {fd(rt['would_be_B']['S5 - S4'])} |")
    for name, a in doc["ablations"].items():
        L.append(f"| {name} | {f4(a['t2_cv']['mixes']['20/40/40']['mrr'])} | {fd(a['t2_cv_minus_S5']['20/40/40'])} | {f4(a['t1']['S5']['mixes']['20/40/40']['mrr'])} | "
                 f"{fd(a['t1_minus_S5']['20/40/40'])} | {fd(a['t1']['S5 - S4']['20/40/40'])} | {fd(a['t1_np']['S5 - S4']['20/40/40'])} | "
                 f"{fd(a['t1']['retier']['would_be_A']['S5 - S4'])} | {fd(a['t1']['retier']['would_be_B']['S5 - S4'])} |")
    L.append("")
    e = doc["expectation"]
    L.append("**The expectation rule** (docs/merges/merge_reranker.md, section 4; items 1 to 4 on the tables' readings; item 5 is the dry run's, item 6 the reviewer's):\n")
    L.append("| item | rule | reading | holds |")
    L.append("|---|---|---|---|")
    L.append(f"| 1 | {e['1']['rule']} | {fd(e['1']['value'], 4)} | {'yes' if e['1']['holds'] else 'no'} |")
    L.append(f"| 2 | {e['2']['rule']} | would-be A {fd(e['2']['would_be_A'], 4)}; would-be B {fd(e['2']['would_be_B'], 4)} | {'yes' if e['2']['holds'] else 'no'} |")
    L.append(f"| 3 | {e['3']['rule']} | {fd(e['3']['value'], 4)} | {'yes' if e['3']['holds'] else 'no'} |")
    L.append(f"| 4 | {e['4']['rule']} | {fd(e['4']['value'], 4)} | {'yes' if e['4']['holds'] else 'no'} |")
    if "dry_run" in doc:
        d = doc["dry_run"]
        L.append(f"| 5 | the dry run passes with the placeholder MRR at or above 0.99 | MRR {d['placeholder_mrr']:.4f} in {d['kernel_s']} s | {'yes' if d['holds'] else 'no'} |")
    L.append("")
    if "end_to_end" in doc:
        L.append(end_to_end_tables(doc["end_to_end"]))
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------- end to end

def end_to_end(doc: dict) -> dict:
    """merge_rerank@poolAB from benchmark/baselines.py next to S4 (merge_prior@poolAB) and S0 (merge@poolAB): per tier and
    condition the MRR@25 with its interval, the four mixes with class 3 as measured, the np slice and the linked subset on
    tier 1, the paired differences, and the train/serve skew check: the end-to-end S5 against the tables' reading of the
    same model (tier 1: the model refit on tier 2; tier 2: the same model, in sample, since the end-to-end run uses the
    one exported model) within 0.005 per condition."""
    from benchmark.conditions import CONDITIONS as ALL
    from benchmark.merge_build_report import mix_values, paired, reading, rr_table, scores, subsets
    from benchmark.merge_rerank import Tier, order_key, rr_by_condition
    from predict.rerank import FEATURES, TreeModel
    labels = {"S5": "merge_rerank@poolAB", "S4": "merge_prior@poolAB", "S0": "merge@poolAB"}
    model = TreeModel.read(Path(__file__).resolve().parent.parent / doc["model"]["path"])
    variant = doc["model"]["variant"]
    out = {"labels": labels, "tiers": {}}
    for tier in (1, 2):
        rr = {k: rr_table(v, tier) for k, v in labels.items()}
        td = {"methods": {}, "paired": {}, "skew_check": {}}
        for name, r in rr.items():
            rec = {"conditions": {}, "mixes": {k: reading(v) for k, v in mix_values(r).items()}, "subsets": {}}
            for c in ALL:
                sc = scores(labels[name], tier, c)
                rec["conditions"][c] = {"mrr": sc["mrr"], "ci95": sc["mrr_ci95"]}
            for g, ids in subsets(tier).items():
                if g in ("np", "linked"):
                    sub = r.loc[r.index.isin(ids)]
                    rec["subsets"][g] = {"n": int(len(sub)), "conditions": {c: round(float(sub[c].mean()), 4) for c in ALL},
                                         "mixes": {k: reading(v) for k, v in mix_values(sub).items()}}
            td["methods"][name] = rec
        for a, b in (("S5", "S4"), ("S5", "S0")):
            d = {c: paired(rr[a][c], rr[b][c]) for c in ALL}
            ma, mb = mix_values(rr[a]), mix_values(rr[b])
            d.update({k: paired(ma[k], mb[k]) for k in ma})
            if tier == 1:
                for g, ids in subsets(1).items():
                    if g in ("np", "linked"):
                        x, y = rr[a].loc[rr[a].index.isin(ids)], rr[b].loc[rr[b].index.isin(ids)]
                        d[g] = {"class1": paired(x["class1"], y["class1"]), "class2": paired(x["class2"], y["class2"]),
                                "20/40/40": paired(mix_values(x)["20/40/40"], mix_values(y)["20/40/40"])}
            td["paired"][f"{a} - {b}"] = d
        t = Tier(tier)
        table = rr_by_condition(t, order_key(t, model.raw(t.matrix(FEATURES)), variant))
        for c in CONDITIONS:
            e = rr["S5"][c].reindex(t.ids).fillna(0.0).to_numpy()
            td["skew_check"][c] = {"end_to_end": round(float(e.mean()), 4), "table": round(float(table[c].mean()), 4), "difference": round(float(e.mean() - table[c].mean()), 4),
                                   "molecules_differing": int((np.abs(e - table[c]) > 1e-9).sum())}
        td["skew_check"]["within_0.005"] = all(abs(v["difference"]) <= 0.005 for v in td["skew_check"].values() if isinstance(v, dict))
        if tier == 2:
            td["skew_check"]["note"] = "tier 2 is read with the one exported model, trained on tier 2 (in sample): the check is of the code path, not of the score"
        out["tiers"][f"t{tier}"] = td
    runs = Path(__file__).resolve().parent.parent / "results" / "merge" / "rerank_runs.json"
    out["runs"] = json.loads(runs.read_text()) if runs.exists() else {}
    return out


def end_to_end_tables(e: dict) -> str:
    from benchmark.conditions import CONDITIONS as ALL
    L = []
    mixes = ("20/40/40", "even", "50/30/20", "60/40/0")
    for tier in (1, 2):
        td = e["tiers"][f"t{tier}"]
        L.append(f"**End to end, tier {tier}** (`benchmark/baselines.py`; MRR@25 with the 95 % interval; the mixes with class 3 as measured"
                 + ("; S5 on tier 2 is in sample: its model was trained there" if tier == 2 else "") + "):\n")
        L.append("| method | " + " | ".join(ALL) + " | " + " | ".join(mixes) + " |")
        L.append("|---|" + "---|" * (len(ALL) + len(mixes)))
        for name in ("S5", "S4", "S0"):
            m = td["methods"][name]
            L.append(f"| {name} `{e['labels'][name].split('@')[0]}` | " + " | ".join(f"{m['conditions'][c]['mrr']:.3f} [{m['conditions'][c]['ci95'][0]:.3f}, {m['conditions'][c]['ci95'][1]:.3f}]" for c in ALL)
                     + " | " + " | ".join(f"{m['mixes'][k]['mrr']:.3f} [{m['mixes'][k]['ci95'][0]:.3f}, {m['mixes'][k]['ci95'][1]:.3f}]" for k in mixes) + " |")
        for k in ("S5 - S4", "S5 - S0"):
            d = td["paired"][k]
            L.append(f"| {k.replace('-', '−')}, paired | " + " | ".join(fd(d[c]) for c in ALL) + " | " + " | ".join(fd(d[m]) for m in mixes) + " |")
        L.append("")
    t1 = e["tiers"]["t1"]
    L.append("End to end, tier 1's np slice and biology-linked subset:\n")
    L.append("| subset | method | class1 | class1_k1 | class2 | class3 | 20/40/40 |")
    L.append("|---|---|---|---|---|---|---|")
    for g in ("np", "linked"):
        for name in ("S5", "S4", "S0"):
            v = t1["methods"][name]["subsets"][g]
            L.append(f"| {g} ({v['n']}) | {name} | " + " | ".join(f"{v['conditions'][c]:.3f}" for c in ("class1", "class1_k1", "class2", "class3"))
                     + f" | {v['mixes']['20/40/40']['mrr']:.3f} [{v['mixes']['20/40/40']['ci95'][0]:.3f}, {v['mixes']['20/40/40']['ci95'][1]:.3f}] |")
        for k in ("S5 - S4", "S5 - S0"):
            d = t1["paired"][k][g]
            L.append(f"| {g} | {k.replace('-', '−')} | {fd(d['class1'])} | - | {fd(d['class2'])} | - | {fd(d['20/40/40'])} |")
    L.append("")
    L.append("The train/serve skew check (the end-to-end S5 against the tables' reading of the exported model; brief: within 0.005 per condition):\n")
    L.append("| tier | " + " | ".join(CONDITIONS) + " | within 0.005 |")
    L.append("|---|" + "---|" * (len(CONDITIONS) + 1))
    for tier in (1, 2):
        ch = e["tiers"][f"t{tier}"]["skew_check"]
        L.append(f"| {tier} | " + " | ".join(f"{ch[c]['end_to_end']:.4f} / {ch[c]['table']:.4f} ({ch[c]['difference'] + 0.0:+.4f}; {ch[c]['molecules_differing']})" for c in CONDITIONS)
                 + f" | {'yes' if ch['within_0.005'] else 'no'} |")
    return "\n".join(L)
