"""Gap round 2, npanatomy: where the recipe loses reciprocal rank on the Enveda natural-product dev slice.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/gap2_npanatomy/npanatomy.py

A diagnosis only. The one model is the champion's recipe without GLACIER's seven columns
(rankers/quickscreen.py fit --out build/quickscreen/base_ng --drop glacier_*; 720 rounds, 8 threads), so that it can
be read on every dev molecule; its readings are a lower bound on the champion. The ordinary tier-1 table is scored
with labtools.evaluate.score_frame (model spec, the joined scorer table that `quickscreen.py read --keep-ids ... --tag
all` wrote), the ranks are checked against that read's per-molecule ranks, and the loss is decomposed for the `np`
slice (171 dev molecules, all would-be A) beside the would-be A molecules of the `gnps` slice, in class 1 (molecules
with other reference spectra, references visible) and class 2 (all, references hidden). The final slice is never
loaded. Writes results/gap2/npanatomy/npanatomy.json and tables.md (refuses to overwrite).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

FIT = ROOT / "build" / "quickscreen" / "base_ng"
OUT = ROOT / "results" / "gap2" / "npanatomy"
EXCLUSIONS = ["benchmark/frozen/exclude_keys.txt", "benchmark/frozen/exclude_alias_keys.txt"]
# column -> higher is better. lib_rank and mass_error_ppm are lower-is-better; poolstruct_np is NP-likeness, read as
# "more natural-product-like is better" (the first round's choice, not a known monotone evidence).
FEATURES = {"lib_best_cosine": True, "lib_rank": False, "pop": True, "n_taxa": True, "ranker_z": True,
            "frag2_weighted": True, "analogue_ap": True, "poolstruct_np": True, "mass_error_ppm": False}
RESAMPLES, SEED, TOP, BIG = 2000, 0, 25, 10**9
MIN_CELL = 15


def ci(values):
    from benchmark.scorer import bootstrap_ci
    lo, hi = bootstrap_ci(np.asarray(values, float), n=RESAMPLES, seed=SEED)
    return [round(float(lo), 4), round(float(hi), 4)]


def mean_ci(values):
    v = np.asarray(values, float)
    return {"mean": round(float(v.mean()), 4), "ci95": ci(v)}


def diff_ci(a, b):
    """mean(a) - mean(b) for two disjoint sets of molecules, each resampled independently."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(SEED)
    d = a[rng.integers(0, len(a), size=(RESAMPLES, len(a)))].mean(axis=1) - b[rng.integers(0, len(b), size=(RESAMPLES, len(b)))].mean(axis=1)
    return {"delta": round(float(a.mean() - b.mean()), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def rr_of(rank):
    rank = np.asarray(rank, np.int64)
    return np.where(rank <= TOP, 1.0 / np.clip(rank, 1, None), 0.0)


def answer_ranks(df, ranks, ids):
    """Per molecule: the best rank over its answer rows (BIG when it has none)."""
    best = pd.Series(np.where(df["is_answer"].to_numpy(bool), ranks, BIG), index=df["molecule_id"]).groupby(level=0).min()
    return best.reindex(ids).fillna(BIG).astype(np.int64)


def better_equal_worse(a, b, higher, lost, n):
    """lost: 1 - rr of each list; n: the population's molecules (so the lost MRR is on the population's scale)."""
    ka = np.where(np.isnan(a), -np.inf, a if higher else -a)  # NaN is worst, as the evaluator orders it
    kb = np.where(np.isnan(b), -np.inf, b if higher else -b)
    return {"answer_better": round(float((ka > kb).mean()), 4), "equal": round(float((ka == kb).mean()), 4),
            "answer_worse": round(float((ka < kb).mean()), 4), "answer_better_n": int((ka > kb).sum()),
            "mrr_lost_where_answer_better": round(float(lost[ka > kb].sum() / n), 4),
            "answer_median": round(float(np.nanmedian(a)), 4) if (~np.isnan(a)).any() else None,
            "leader_median": round(float(np.nanmedian(b)), 4) if (~np.isnan(b)).any() else None,
            "answer_nan_share": round(float(np.isnan(a).mean()), 4), "leader_nan_share": round(float(np.isnan(b).mean()), 4)}


def analyse(df, ids, inputs, model_features):
    """df: one condition's ordinary rows with the model's rank in `rank` and the scorers' columns joined."""
    from labtools.evaluate import score_frame
    n = len(ids)
    sub = df[df["molecule_id"].isin(ids)].reset_index(drop=True)
    rank = answer_ranks(sub, sub["rank"].to_numpy(), ids)
    r = rank.to_numpy()
    rr = rr_of(r)
    in_table = sub.groupby("molecule_id")["is_answer"].any().reindex(ids).fillna(False).to_numpy(bool)
    out = {"n": n, "mrr": mean_ci(rr), "retrieval_recall": round(float(in_table.mean()), 4),
           "mrr_lost_total": round(float((1.0 - rr).mean()), 4)}

    # 1. loss decomposition
    buckets = {"not_in_300": ~in_table, "in_300_rank_over_25": in_table & (r > TOP),
               "rank_2_to_25": in_table & (r >= 2) & (r <= TOP), "rank_1": in_table & (r == 1)}
    out["buckets"] = {name: {"n": int(m.sum()), "share": round(float(m.mean()), 4),
                             "mrr_lost": mean_ci((1.0 - rr) * m)} for name, m in buckets.items()}
    out["answer_row_deduplicated_or_invalid"] = int((in_table & (r > 300)).sum())
    out["rank_histogram"] = {k: int(v) for k, v in (("1", (r == 1).sum()), ("2", (r == 2).sum()), ("3", (r == 3).sum()),
                                                      ("4-5", ((r >= 4) & (r <= 5)).sum()), ("6-10", ((r >= 6) & (r <= 10)).sum()),
                                                      ("11-25", ((r >= 11) & (r <= 25)).sum()), ("26-300", ((r > 25) & (r <= 300)).sum()))}

    # 2. who is first (answer in the 300, not first)
    beaten_mask = in_table & (r >= 2)
    beaten = [m for m, ok in zip(ids, beaten_mask) if ok]
    rows = sub[sub["molecule_id"].isin(beaten)]
    answers = sub[sub["is_answer"]].sort_values(["molecule_id", "rank"]).drop_duplicates("molecule_id").set_index("molecule_id")
    ans = answers.loc[beaten]
    lead = rows[rows["rank"] == 1].set_index("molecule_id").loc[beaten]
    same = ans["composition"].to_numpy() == lead["composition"].to_numpy()
    lead_hit, ans_hit = lead["lib_above_cutoff"].to_numpy() > 0, ans["lib_above_cutoff"].to_numpy() > 0
    lead_b = lead["tier_b"].to_numpy() > 0
    lost = pd.Series(1.0 - rr, index=ids).loc[beaten].to_numpy()

    def share(mask):
        return round(float(mask.mean()), 4) if len(mask) else None

    who = {"n": len(beaten), "leader_same_formula": int(same.sum()), "leader_same_formula_share": share(same),
           "leader_tier_b": int(lead_b.sum()), "answer_tier_b": int((ans["tier_b"].to_numpy() > 0).sum()),
           "leader_library_hit": int(lead_hit.sum()), "leader_library_hit_share": share(lead_hit),
           "answer_library_hit": int(ans_hit.sum()), "answer_library_hit_share": share(ans_hit),
           "leader_hit_by_answer_hit": {f"leader_{'hit' if lh else 'no_hit'}_answer_{'hit' if ah else 'no_hit'}":
                                        {"n": int(((lead_hit == lh) & (ans_hit == ah)).sum()),
                                         "mrr_lost": round(float(lost[(lead_hit == lh) & (ans_hit == ah)].sum() / n), 4)}
                                        for lh in (True, False) for ah in (True, False)},
           # exclusive kinds of leader: their MRR lost adds up to the loss of "in the 300, not first"
           "mrr_lost_by_leader_kind": {f"{'same' if s else 'other'}_formula_{'library_hit' if h else 'no_hit'}":
                                       {"n": int(((same == s) & (lead_hit == h)).sum()),
                                        "mrr_lost": round(float(lost[(same == s) & (lead_hit == h)].sum() / n), 4)}
                                       for s in (True, False) for h in (True, False)},
           "features": {f: better_equal_worse(ans[f].to_numpy(float), lead[f].to_numpy(float), higher, lost, n) for f, higher in FEATURES.items()}}
    # every column the model reads, without a direction: the answer's value higher / equal / lower than the leader's (NaN lowest)
    who["all_model_columns_answer_higher_equal_lower"] = {}
    for f in model_features:
        a, b = np.nan_to_num(ans[f].to_numpy(float), nan=-np.inf), np.nan_to_num(lead[f].to_numpy(float), nan=-np.inf)
        who["all_model_columns_answer_higher_equal_lower"][f] = [round(float((a > b).mean()), 3), round(float((a == b).mean()), 3), round(float((a < b).mean()), 3)] if len(a) else None
    out["who_is_first"] = who

    # the answer's own library evidence over every retrieved answer (class 1: its references are visible)
    got = answers.reindex(ids)
    hit_all = (got["lib_above_cutoff"].to_numpy(float) > 0) & in_table
    out["answer_library_hit"] = {
        "hit": {"n": int(hit_all.sum()), "mrr": round(float(rr[hit_all].mean()), 4) if hit_all.any() else None,
                "mrr_lost": mean_ci((1.0 - rr) * hit_all)},
        "retrieved_no_hit": {"n": int((in_table & ~hit_all).sum()), "mrr": round(float(rr[in_table & ~hit_all].mean()), 4) if (in_table & ~hit_all).any() else None,
                             "mrr_lost": mean_ci((1.0 - rr) * (in_table & ~hit_all))}}

    # counterfactual ranks: the answer's rank with one kind of competitor above it removed (the kinds overlap)
    a_rank = sub["molecule_id"].map(rank).to_numpy()
    a_comp = sub["molecule_id"].map(answers["composition"].reindex(ids)).to_numpy()
    above = (sub["rank"].to_numpy() < a_rank) & (a_rank < BIG)
    same_c = sub["composition"].to_numpy() == a_comp
    tier_b = sub["tier_b"].to_numpy() > 0
    hit = sub["lib_above_cutoff"].to_numpy(float) > 0
    kinds = {"same_formula_isomers": above & same_c, "other_formulas": above & ~same_c,
             "tier_A_competitors": above & ~tier_b, "tier_B_competitors": above & tier_b,
             "library_hits": above & hit, "non_hits": above & ~hit,
             "same_formula_library_hits": above & same_c & hit, "same_formula_non_hits": above & same_c & ~hit}
    out["competitors_above_answer"] = {}
    for name, mask in kinds.items():
        count = pd.Series(mask, index=sub["molecule_id"]).groupby(level=0).sum().reindex(ids).fillna(0).to_numpy(np.int64)
        cf = np.where(r < BIG, r - count, BIG)
        out["competitors_above_answer"][name] = {
            "mean_count_when_beaten": round(float(count[beaten_mask & (r <= 300)].mean()), 2) if (beaten_mask & (r <= 300)).any() else None,
            "mrr_if_removed": round(float(rr_of(cf).mean()), 4), "mrr_at_stake": mean_ci(rr_of(cf) - rr)}
    out["absent_stake_at_retrieved_mean"] = round(float((~in_table).mean() * rr[in_table].mean()), 4) if in_table.any() else None

    # 3. single-column orders within the 300 (ties by S4's position, NaN last, metric keys deduplicated)
    out["single_column_mrr"] = {}
    column_rank = {}
    for f, higher in {**FEATURES, "position": False}.items():
        fr = answer_ranks(sub, score_frame(sub, {"column": f, "higher_better": higher}, "ordinary", inputs), ids)
        frr = rr_of(fr.to_numpy())
        column_rank[f] = fr.to_numpy()
        out["single_column_mrr"][f] = {**mean_ci(frr), "rank_1": int((fr.to_numpy() == 1).sum()),
                                       "model_minus_column": {**mean_ci(rr - frr), "model_better": int((rr > frr).sum()), "model_worse": int((rr < frr).sum())}}

    # first stage: the answer's S4 position
    pos = pd.Series(np.where(sub["is_answer"].to_numpy(bool), sub["position"].to_numpy(np.int64), BIG), index=sub["molecule_id"])
    pos = pos.groupby(level=0).min().reindex(ids).fillna(BIG).to_numpy()
    out["s4_recall"] = {str(k): round(float((pos <= k).mean()), 4) for k in (1, 5, 25, 100, 300)}
    ppm = answers["mass_error_ppm"].to_numpy(float)
    out["answer_mass_error_ppm_when_retrieved"] = {"n": len(ppm), "median": round(float(np.median(ppm)), 3), "p90": round(float(np.percentile(ppm, 90)), 3),
                                                   "max": round(float(ppm.max()), 3), "share_over_5ppm": round(float((ppm > 5).mean()), 4)}
    return out, {"rank": r, "rr": rr, "in_table": in_table, "missing": [m for m, ok in zip(ids, in_table) if not ok], "column_rank": column_rank}


def cells(meta, arrays):
    """Item 4: the loss by what the query looks like. meta is indexed by the population's ids in the arrays' order."""
    rr, r, in_table = arrays["rr"], arrays["rank"], arrays["in_table"]
    adducts = [set(a.split(",")) for a in meta["adducts"].astype(str)]
    nq = meta["n_query_spectra"].to_numpy(int)
    na = np.array([len(a) for a in adducts])
    modes = meta["ion_modes"].astype(str).to_numpy()
    groups = {
        "ion_modes": {"positive only": modes == "positive", "negative only": modes == "negative", "both": modes == "negative+positive"},
        "has_[M+H]+": {"yes": np.array(["[M+H]+" in a for a in adducts]), "no": np.array(["[M+H]+" not in a for a in adducts])},
        "has_adduct": {x: np.array([x in a for a in adducts]) for x in sorted({x for a in adducts for x in a})},
        "n_adducts": {"1": na == 1, "2": na == 2, "3+": na >= 3},
        "n_query_spectra": {"1": nq == 1, "2-4": (nq >= 2) & (nq <= 4), "5+": nq >= 5},
        "mass_bin": {v: (meta["mass_bin"].astype(str) == v).to_numpy() for v in sorted(set(meta["mass_bin"].astype(str)))},
        "refs": {v: (meta["refs"].astype(str) == v).to_numpy() for v in sorted(set(meta["refs"].astype(str)))},
    }
    out = {}
    for g, masks in groups.items():
        out[g] = {}
        for name, m in masks.items():
            k = int(m.sum())
            if not k:
                continue
            cell = {"n": k, "mrr": mean_ci(rr[m]), "rank_1": int((r[m] == 1).sum()), "not_in_300": int((~in_table[m]).sum()),
                    "interpretable": k >= MIN_CELL}
            if k < len(m):
                cell["minus_rest"] = diff_ci(rr[m], rr[~m])
            for f in ("lib_best_cosine", "position"):  # the model against the two strongest class-1 single orders, per cell
                d = rr[m] - rr_of(arrays["column_rank"][f][m])
                cell[f"model_minus_{f}"] = {**mean_ci(d), "model_better": int((d > 0).sum()), "model_worse": int((d < 0).sum())}
            out[g][name] = cell
    return out


def fmt(x):
    return f"{x['mean']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"


def render(result):
    pops = result["populations"]
    order = [k for k in ("np_class1", "np_class2", "gnps_A_class1", "gnps_A_class2") if k in pops]
    L = ["## 1. Loss decomposition (molecules; MRR@25 lost)", "",
         "| population | n | MRR | not in the 300 | in 300, rank > 25 | rank 2 to 25 | rank 1 |", "|---|---:|---|---|---|---|---:|"]
    for k in order:
        p, b = pops[k], pops[k]["buckets"]
        L.append(f"| {k} | {p['n']} | {fmt(p['mrr'])} | " + " | ".join(f"{b[x]['n']}; {fmt(b[x]['mrr_lost'])}" for x in ("not_in_300", "in_300_rank_over_25", "rank_2_to_25")) + f" | {b['rank_1']['n']} |")
    L += ["", "Rank of the answer (molecules): " + "; ".join(f"{k}: " + ", ".join(f"{a} {b}" for a, b in pops[k]["rank_histogram"].items()) for k in order), "",
          "Class 1 minus class 2 on the same molecules (refs >= 1): " + "; ".join(
              f"{k}: {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}], n {v['n']}, class 1 better on {v['class1_better']}, worse on {v['class1_worse']}"
              for k, v in result["class1_minus_class2"].items()), "",
          "## 2. Who is first (answer among the 300, not first)", "",
          "| population | lists | leader same formula | leader tier B | leader a library hit | answer a library hit | lost to: isomer hit / isomer no hit / other-formula hit / other-formula no hit (n; MRR) |", "|---|---:|---:|---:|---:|---:|---|"]
    for k in order:
        w = pops[k]["who_is_first"]
        kinds = w["mrr_lost_by_leader_kind"]
        L.append(f"| {k} | {w['n']} | {w['leader_same_formula']} | {w['leader_tier_b']} | {w['leader_library_hit']} | {w['answer_library_hit']} | " +
                 " / ".join(f"{kinds[x]['n']}; {kinds[x]['mrr_lost']:.3f}" for x in ("same_formula_library_hit", "same_formula_no_hit", "other_formula_library_hit", "other_formula_no_hit")) + " |")
    L += ["", "Answer against the leader, shares better / equal / worse (NaN counts as worst):", "",
          "| column | " + " | ".join(f"{k} ({pops[k]['who_is_first']['n']})" for k in order) + " |", "|---|" + "---|" * len(order)]
    for f in FEATURES:
        L.append(f"| `{f}` | " + " | ".join("{answer_better:.2f} / {equal:.2f} / {answer_worse:.2f}".format(**pops[k]["who_is_first"]["features"][f]) for k in order) + " |")
    L += ["", "Lists (and MRR lost in them) where the answer is not first although it is better than the leader on the column:", "",
          "| column | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for f in FEATURES:
        L.append(f"| `{f}` | " + " | ".join("{answer_better_n}; {mrr_lost_where_answer_better:.3f}".format(**pops[k]["who_is_first"]["features"][f]) for k in order) + " |")
    L += ["", "Leader a library hit or not, by answer a library hit or not (lists; MRR lost):", "",
          "| population | leader hit, answer hit | leader hit, answer not | leader not, answer hit | neither |", "|---|---|---|---|---|"]
    for k in order:
        t = pops[k]["who_is_first"]["leader_hit_by_answer_hit"]
        L.append(f"| {k} | " + " | ".join(f"{t[x]['n']}; {t[x]['mrr_lost']:.3f}" for x in ("leader_hit_answer_hit", "leader_hit_answer_no_hit", "leader_no_hit_answer_hit", "leader_no_hit_answer_no_hit")) + " |")
    L += ["", "MRR at stake if one kind of competitor above the answer were removed (kinds overlap; bounds, not gains):", "",
          "| removed | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for name in pops[order[0]]["competitors_above_answer"]:
        L.append(f"| {name} | " + " | ".join("+" + fmt(pops[k]["competitors_above_answer"][name]["mrr_at_stake"]) for k in order) + " |")
    L += ["", "The answer's own library evidence (`lib_above_cutoff`), molecules; MRR of them; MRR lost:", "",
          "| population | answer is a hit | retrieved, not a hit |", "|---|---|---|"]
    for k in order:
        a = pops[k]["answer_library_hit"]
        L.append(f"| {k} | " + " | ".join(f"{a[x]['n']}; {a[x]['mrr']}; {fmt(a[x]['mrr_lost'])}" for x in ("hit", "retrieved_no_hit")) + " |")
    L += ["", "## 3. Single-column orders within the 300 (ties by S4's position, NaN last)", "",
          "| order | " + " | ".join(order) + " |", "|---|" + "---|" * len(order),
          "| the model (`base_ng`) | " + " | ".join(fmt(pops[k]["mrr"]) for k in order) + " |"]
    for f in ["position", *FEATURES]:
        L.append(f"| `{f}` | " + " | ".join(fmt(pops[k]["single_column_mrr"][f]) for k in order) + " |")
    L += ["", "The model minus each single-column order, paired on the same molecules (molecules where the model is better / worse):", "",
          "| order | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for f in ["position", *FEATURES]:
        L.append(f"| `{f}` | " + " | ".join("{mean:+.3f} [{lo:+.3f}, {hi:+.3f}] ({b} / {w})".format(
            mean=x["mean"], lo=x["ci95"][0], hi=x["ci95"][1], b=x["model_better"], w=x["model_worse"])
            for x in (pops[k]["single_column_mrr"][f]["model_minus_column"] for k in order)) + " |")
    L += ["", "S4 recall of the answer at positions 1 / 5 / 25 / 100 / 300: " + "; ".join(
        f"{k}: " + " / ".join(f"{pops[k]['s4_recall'][x]:.3f}" for x in ("1", "5", "25", "100", "300")) for k in order), "",
          "## 4. The loss by what the query looks like", ""]
    for slice_name in ("np", "gnps_A"):
        c1, c2 = result["cells"].get(f"{slice_name}_class1"), result["cells"].get(f"{slice_name}_class2")
        L += [f"### {slice_name}", "", "| cell | n | class 1 MRR | class 1: cell minus rest | class 2 MRR | class 2: cell minus rest |", "|---|---:|---|---|---|---|"]
        for g in c2:
            for name, b in c2[g].items():
                a = (c1 or {}).get(g, {}).get(name)

                def rest(x):
                    return f"{x['minus_rest']['delta']:+.3f} [{x['minus_rest']['ci95'][0]:+.3f}, {x['minus_rest']['ci95'][1]:+.3f}]" if x and "minus_rest" in x else ""
                small = "" if b["interpretable"] else " (under 15: not interpreted)"
                n = f"- / {b['n']}" if not a else f"{b['n']}" if a["n"] == b["n"] else f"{a['n']} / {b['n']}"
                L.append(f"| {g}: {name}{small} | {n} | {fmt(a['mrr']) if a else ''} | {rest(a)} | {fmt(b['mrr'])} | {rest(b)} |")
        L.append("")
    L += ["### Class 1: the model minus the `lib_best_cosine` order, by cell (paired; molecules where the model is better / worse)", "",
          "| cell | np | gnps_A |", "|---|---|---|"]
    c_np, c_g = result["cells"]["np_class1"], result["cells"]["gnps_A_class1"]
    for g in ("refs", "n_query_spectra", "ion_modes", "has_[M+H]+", "mass_bin"):
        for name in sorted(set(c_np[g]) | set(c_g.get(g, {}))):
            def cellfmt(c):
                if not c:
                    return ""
                x = c["model_minus_lib_best_cosine"]
                return f"n {c['n']}: {x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] ({x['model_better']} / {x['model_worse']})"
            L.append(f"| {g}: {name} | {cellfmt(c_np[g].get(name))} | {cellfmt(c_g.get(g, {}).get(name))} |")
    L.append("")
    return "\n".join(L) + "\n"


def main():
    from labtools.artifacts import read_json
    from labtools.evaluate import Inputs, ids_file, join_features, metric_keys, score_frame
    from rankers import realistic as R
    from rankers.gap_anatomy.anatomy import why_absent
    from rankers.report import per_molecule
    record_path = OUT / "npanatomy.json"
    if record_path.exists():
        raise SystemExit(f"{record_path} exists: completed evidence is not overwritten")
    inputs = Inputs(os.environ["MASS_SPEC_INPUT_ROOT"])
    suite = read_json(ROOT / "suites" / "dev-v2-top300.json")
    record = read_json(FIT / "evaluation_all" / "result.json")  # the quickscreen read of the same model on every dev molecule
    frozen = read_json(inputs.path(suite["frozen"]))["molecules"]
    dev = sorted(set(map(str, frozen)) - ids_file(inputs.path(suite["exclude"])))
    if dev != record["selection"]["molecule_ids"]:
        raise SystemExit("selection differs from the quickscreen read's")
    if not R.dev_mask(dev).all():
        raise SystemExit("a final-slice molecule in the selection")
    meta = pq.read_table(inputs.path(suite["metadata"]), filters=[("molecule_id", "in", dev)],
                         columns=["molecule_id", "slice", "refs", "mass_bin", "ion_modes", "adducts", "n_query_spectra"]).to_pandas()
    meta["molecule_id"] = meta["molecule_id"].astype(str)
    feat_cols = ["condition", "molecule_id", "is_answer", "in_window", "answer_in_window", "ranker_rank", "candidate_tier", "pool_tier",
                 "window_size_A", "window_size_B", "ppm", "adducts", "n_query_spectra", "would_be"]
    features = pq.read_table(inputs.path(suite["would_be"]), columns=feat_cols,
                             filters=[("molecule_id", "in", dev), ("condition", "in", ["class1", "class2"])]).to_pandas()
    features["molecule_id"] = features["molecule_id"].astype(str)
    wb = features[["molecule_id", "would_be"]].drop_duplicates()
    meta = meta.merge(wb, on="molecule_id", validate="one_to_one").set_index("molecule_id").loc[dev]
    slices = {"np": meta.index[meta["slice"] == "np"].tolist(),
              "gnps_A": meta.index[(meta["slice"] == "gnps") & (meta["would_be"] == "A")].tolist()}
    if set(meta.loc[slices["np"], "would_be"]) != {"A"}:
        raise SystemExit("the np slice is not all would-be A")
    sel = sorted(slices["np"] + slices["gnps_A"])
    has_refs = meta["refs"].astype(str) != "0"

    # the queries: the per-spectrum adducts and modes must agree with the answers table's per-molecule summary
    q = pq.read_table(inputs.path("build/benchmark/tier1_queries.parquet"), filters=[("molecule_id", "in", sel)],
                      columns=["molecule_id", "adduct", "ionization_mode", "instrument_type"]).to_pandas()
    q["molecule_id"] = q["molecule_id"].astype(str)
    per = q.groupby("molecule_id").agg(n=("adduct", "size"), adducts=("adduct", lambda s: ",".join(sorted(set(s)))),
                                       modes=("ionization_mode", lambda s: "+".join(sorted(set(s))))).reindex(sel)
    if not ((per["n"].to_numpy() == meta.loc[sel, "n_query_spectra"].to_numpy()).all()
            and (per["adducts"].to_numpy() == np.array([",".join(sorted(a.split(","))) for a in meta.loc[sel, "adducts"].astype(str)])).all()
            and (per["modes"].to_numpy() == meta.loc[sel, "ion_modes"].astype(str).to_numpy()).all()):
        raise SystemExit("tier1_queries disagrees with tier1_answers on spectra, adducts or ion modes")
    qnp = q[q["molecule_id"].isin(slices["np"])]

    keys = metric_keys(suite, inputs)
    tables = FIT / "tables_all" / "ordinary.parquet"
    spec = {"version": 1, "name": "base_ng", "model": str(FIT / "model.json"), "scores": {"ordinary": str(tables)},
            "training_exclusions": EXCLUSIONS}
    fit = read_json(FIT / "fit.json")
    if any(f.startswith("glacier_") for f in fit["features"]):
        raise SystemExit("the model has GLACIER columns: it cannot be read on every dev molecule")
    result = {"what": "gap2-npanatomy: where the GLACIER-free recipe loses on the np slice, beside gnps would-be A",
              "model": {"fit": "rankers/quickscreen.py fit --out build/quickscreen/base_ng --drop glacier_* (720 rounds, 8 threads, seed 0)",
                        "rounds": fit["rounds"], "threads": fit["threads"], "seed": fit["seed"], "n_features": len(fit["features"]),
                        "dropped": fit["dropped"], "training_molecules": fit["training_molecules"],
                        "quickscreen_read_all_dev": read_json(FIT / "screen_all.json")["slices"]},
              "metric": "MRR@25", "bootstrap": {"resamples": RESAMPLES, "seed": SEED, "over": "molecules"},
              "selection": {"n_dev_tier1": len(dev), "np": len(slices["np"]), "gnps_would_be_A": len(slices["gnps_A"]),
                            "class1": "molecules with refs != '0', condition class1", "class2": "all, condition class2", "table": "ordinary"},
              "np_spectra": {"n": int(len(qnp)), "by_adduct": qnp["adduct"].value_counts().to_dict(),
                             "by_mode": qnp["ionization_mode"].value_counts().to_dict(), "by_instrument": qnp["instrument_type"].value_counts().to_dict()},
              "column_direction_higher_is_better": FEATURES, "rank_check": {}, "populations": {}, "cells": {}, "absent_answers": {},
              "class1_minus_class2": {}, "np_per_molecule": {}}
    rr_by = {}
    for cond, recorded in (("class1", "class1_refs"), ("class2", "class2_A")):
        df = pq.read_table(inputs.path(suite["tables"]["ordinary"]), filters=[("molecule_id", "in", sel), ("condition", "==", cond)]).to_pandas()
        df["molecule_id"] = df["molecule_id"].astype(str)
        df = df.reset_index(drop=True)
        df["_metric_key"] = df["candidate_key"].map(keys)
        ranks = score_frame(df, spec, "ordinary", inputs, suite["scope"])
        df = join_features(df, tables)
        df["rank"] = ranks
        csel = [m for m in sel if has_refs[m]] if cond == "class1" else sel
        # check against the quickscreen read's per-molecule ranks before anything is read
        pm = per_molecule(df, {"mine": ranks}, csel)
        pm["retrieved"] = df.groupby("molecule_id")["is_answer"].any().reindex(csel).fillna(False).astype(bool)
        rec = pd.DataFrame(record["per_molecule"][recorded]).set_index("molecule_id").loc[csel]
        agree = bool((pm["mine_rank"].to_numpy() == rec["candidate_rank"].to_numpy()).all()
                     and (pm["retrieved"].to_numpy() == rec["retrieved"].to_numpy()).all())
        result["rank_check"][cond] = {"n": len(csel), "ranks_and_retrieved_agree_with_quickscreen_read": agree,
                                      "mrr": round(float(pm["mine_rr"].mean()), 6), "recorded_mrr_same_molecules": round(float(rec["candidate_rr"].mean()), 6)}
        if not agree:
            raise SystemExit(f"{cond}: ranks differ from the quickscreen read: {result['rank_check'][cond]}")
        for name, ids in slices.items():
            pids = [m for m in ids if has_refs[m]] if cond == "class1" else list(ids)
            key = f"{name}_{cond}"
            result["populations"][key], arrays = analyse(df, pids, inputs, fit["features"])
            result["cells"][key] = cells(meta.loc[pids], arrays)
            result["absent_answers"][key] = why_absent(features[features["condition"] == cond], arrays["missing"])
            rr_by[key] = pd.Series(arrays["rr"], index=pids)
            if name == "np":
                result["np_per_molecule"][cond] = [
                    {"molecule_id": m, "rank": int(k) if k <= 300 else None, "retrieved": bool(t), "adducts": str(meta.at[m, "adducts"]),
                     "ion_modes": str(meta.at[m, "ion_modes"]), "n_query_spectra": int(meta.at[m, "n_query_spectra"]), "refs": str(meta.at[m, "refs"]),
                     "mass_bin": str(meta.at[m, "mass_bin"]),
                     "rank_by_lib_best_cosine": int(c) if c <= 300 else None, "rank_by_position": int(s4) if s4 <= 300 else None}
                    for m, k, t, c, s4 in zip(pids, arrays["rank"], arrays["in_table"], arrays["column_rank"]["lib_best_cosine"], arrays["column_rank"]["position"])]
        del df
    for name in slices:
        a, b = rr_by[f"{name}_class1"], rr_by[f"{name}_class2"]
        d = (a - b.loc[a.index]).to_numpy()
        result["class1_minus_class2"][name] = {"n": len(d), **{k if k != "mean" else "delta": v for k, v in mean_ci(d).items()},
                                               "class1_better": int((d > 0).sum()), "class1_worse": int((d < 0).sum())}
    result["inputs"] = {k: v for k, v in sorted(inputs.identities.items())}
    result["git_commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    OUT.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    (OUT / "tables.md").write_text(render(result))
    print(json.dumps(result["rank_check"], indent=1))
    print(render(result))
    print("wrote", record_path)


if __name__ == "__main__":
    main()
