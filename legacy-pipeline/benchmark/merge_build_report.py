"""The merge end to end on the benchmark (docs/merges/merge_build.md, section 2): the four submissions' methods scored through
benchmark/baselines.py's ranker hook on both tiers and the six conditions, read here from
results/benchmark/<label>_t{tier}_{condition}.scores.json and .per_molecule.csv.

  .venv/bin/python -I benchmark/merge_build_report.py            # results/merge/build.json
  .venv/bin/python -I benchmark/merge_build_report.py --tables   # the README tables, from build.json

What it computes: per tier, method and condition the MRR@25 with its bootstrap interval, hit@1 and hit@25; the four
mixes of benchmark.run.MIXES (a per-molecule value w1 rr(class1) + w2 rr(class2) + w3 rr(class3), so the interval is a
bootstrap over molecules); the np slice and the biology-linked subset on tier 1 (build/ranker/linked_answers_t1.txt);
the paired differences S0 - S1, S1 - S2 and S0 - S3 per condition and per mix (benchmark.scorer.paired_difference,
1,000 resamples, seed 0); and the checks of section 2:

  S1 against the feature table   tier 1, merge_tierA against "library mean + S1 adduct weights" at cutoff 0.7 and 5 ppm
                                 (results/merge/experiments.json, sweeps.H), molecule by molecule from the first round's
                                 tables (build/merge/features_t1.parquet and spectrum_scores_t1.parquet): the difference
                                 split into the fill's part (molecules whose table holds no accepted candidate, so that
                                 an answer the end-to-end list finds can only come from the 10 ppm fill, which the table
                                 does not have) and the rest, which must be within 0.005
  S2 against formula_random      merge_random's class-2 MRR next to formula_random@poolA's, paired
  S0 against T4b                 results/merge/tierb/experiments.json, t4b_merge, R1_mean with the prior g 0.6 at
                                 20/40/40: read with the 346 would-be-B answers re-tiered (tier B, behind the prior) and
                                 the plain mean over spectra, while the end-to-end run keeps those answers as tier-A rows
                                 and uses the S1 weights; so the comparable readings are the would-be-A molecules and
                                 tier 2, and the paired S0 - S1 differences against T4b's (g 0.6) - A ones
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import BUILD as BENCH_BUILD, RESULTS as BENCH_RESULTS, ROOT  # noqa: E402
from benchmark.conditions import CONDITIONS  # noqa: E402
from benchmark.run import MIXES  # noqa: E402
from benchmark.scorer import bootstrap_ci, paired_difference  # noqa: E402

OUT = ROOT / "results" / "merge" / "build.json"
RUNS = ROOT / "results" / "merge" / "build_runs.json"
FIRST_ROUND = ROOT / "results" / "merge" / "experiments.json"
TIERB = ROOT / "results" / "merge" / "tierb" / "experiments.json"
from labtools.paths import input_path
MERGE_BUILD = input_path("build/merge")
LINKED = ROOT / "build" / "ranker" / "linked_answers_t{tier}.txt"
LABELS = {"S0": "merge@poolAB", "S1": "merge_tierA@poolA", "S3": "merge_nolib@poolAB", "S2": "merge_random@poolA"}
PAIRS = (("S0", "S1"), ("S1", "S2"), ("S0", "S3"))
CHECK_TOLERANCE = 0.005
MIX_SHORT = {"even": "even", "mostly known (50/30/20)": "50/30/20", "mostly new (20/40/40)": "20/40/40", "classes 1 and 2 only (60/40/0)": "60/40/0"}


def r4(x) -> float:
    return round(float(x), 4)


def per_molecule(label: str, tier: int, condition: str) -> pd.DataFrame:
    p = BENCH_RESULTS / f"{label}_t{tier}_{condition}.per_molecule.csv"
    df = pd.read_csv(p, dtype={"molecule_id": str})
    return df[["molecule_id", "rank", "rr"]]


def scores(label: str, tier: int, condition: str) -> dict:
    return json.loads((BENCH_RESULTS / f"{label}_t{tier}_{condition}.scores.json").read_text())


def answers(tier: int) -> pd.DataFrame:
    a = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "slice"])
    a["molecule_id"] = a["molecule_id"].astype(str)
    return a


def rr_table(label: str, tier: int) -> pd.DataFrame:
    """molecule_id x condition reciprocal ranks of one method on one tier."""
    out = None
    for c in CONDITIONS:
        d = per_molecule(label, tier, c).rename(columns={"rr": c})[["molecule_id", c]]
        out = d if out is None else out.merge(d, on="molecule_id", how="outer")
    return out.set_index("molecule_id").sort_index()


def mix_values(rr: pd.DataFrame) -> dict[str, pd.Series]:
    return {MIX_SHORT[name]: w1 * rr["class1"] + w2 * rr["class2"] + w3 * rr["class3"] for name, (w1, w2, w3) in MIXES.items()}


def reading(values: pd.Series) -> dict:
    v = values.to_numpy(float)
    lo, hi = bootstrap_ci(v)
    return {"n": int(len(v)), "mrr": r4(v.mean()), "ci95": [r4(lo), r4(hi)]}


def paired(a: pd.Series, b: pd.Series) -> dict:
    d = paired_difference(pd.DataFrame({"molecule_id": a.index, "rr": a.to_numpy()}), pd.DataFrame({"molecule_id": b.index, "rr": b.to_numpy()}))
    return {"n": d["n"], "difference": r4(d["difference"]), "ci95": [r4(x) for x in d["ci95"]], "share_positive": round(d["share_positive"], 3)}


def subsets(tier: int) -> dict[str, set]:
    a = answers(tier)
    out = {"all": set(a["molecule_id"])}
    if tier == 1:
        out["np"] = set(a.loc[a["slice"] == "np", "molecule_id"])
        out["linked"] = set(Path(str(LINKED).format(tier=tier)).read_text().split())
        wb = would_be_tiers()
        for g in ("A", "B", "3"):
            out[f"would_be_{g}"] = {m for m, t in wb.items() if t == g}
    return out


def would_be_tiers() -> dict[str, str]:
    """Per tier-1 molecule its would-be tier on the hidden test (the tier-B evaluation's `would_be`)."""
    t = pd.read_parquet(MERGE_BUILD / "features_t1_AB.parquet", columns=["molecule_id", "would_be"]).drop_duplicates("molecule_id")
    return dict(zip(t["molecule_id"].astype(str), t["would_be"].astype(str)))


# ------------------------------------------------------------------------------------------------------------ the checks

def table_reading_s1(tier: int = 1) -> dict[str, pd.Series]:
    """The first round's feature-table reading of "library mean + S1 adduct weights" with R1 at 0.7 (sweeps.H's
    configuration), per molecule and condition, and the molecules whose table holds an accepted candidate."""
    from benchmark.merge_experiments import SpectrumScores, load_tier, mrr_of, rule_order
    from benchmark.merge_sweeps import with_library_score, with_ranker_score
    doc = json.loads(FIRST_ROUND.read_text())
    w = doc["secondary"]["S1"]["weights"]
    T = load_tier(tier)
    s = SpectrumScores(tier, T["class2"])
    T = with_library_score(with_ranker_score(T, s, "weighted", w), "mean")
    out = {}
    for c, t in T.items():
        rr = mrr_of(t, rule_order(t, "R1", c=0.7))["rr"]
        has = np.zeros(t.n_mol, bool)
        has[t.mol[t.is_answer]] = True
        out[c] = pd.DataFrame({"rr": rr, "has_answer_row": has}, index=pd.Index(t.molecule_ids, name="molecule_id"))
    return out


def check_s1(rr: dict, tables: dict) -> dict:
    """End-to-end merge_tierA against the feature table, per tier and condition: the difference, its fill part, the
    rest (the check), and the molecules that differ. Tier 1 is the check of section 2 (the table reading is sweeps.H's
    tier-1 value); tier 2 is an addition (the table reading is in-sample there; its mix is sweeps.H's tier2_mix)."""
    doc = json.loads(FIRST_ROUND.read_text())
    h = doc["sweeps"]["H"]["library mean + S1 adduct weights"]["R1|20/40/40"]
    out = {"reference": "results/merge/experiments.json sweeps.H['library mean + S1 adduct weights']['R1|20/40/40'] (c 0.7)", "tolerance": CHECK_TOLERANCE}
    for tier in (1, 2):
        e2e, td = rr[("S1", tier)], {}
        for c, t in tables[tier].items():
            x = e2e[c].reindex(t.index)
            diff = x - t["rr"]
            fill = (x.where(~t["has_answer_row"], 0.0) - t["rr"].where(~t["has_answer_row"], 0.0))
            rest = diff - fill
            td[c] = {"end_to_end": r4(x.mean()), "table_recomputed": r4(t["rr"].mean()), "sweeps_H": h["tier1"][c] if tier == 1 else None,
                     "difference": r4(diff.mean()), "fill_part": r4(fill.mean()), "rest": r4(rest.mean()),
                     "molecules_differing": int((diff.abs() > 1e-12).sum()), "molecules_gained_by_fill": int((fill > 0).sum()),
                     "molecules_differing_otherwise": int((rest.abs() > 1e-12).sum()),
                     "pass": bool(abs(rest.mean()) <= CHECK_TOLERANCE and (tier == 2 or abs(t["rr"].mean() - h["tier1"][c]) <= 1e-4))}
        out[f"t{tier}"] = td
    t2 = tables[2]
    out["t2_table_mix_20/40/40"] = {"recomputed": r4(0.2 * t2["class1"]["rr"].mean() + 0.4 * t2["class2"]["rr"].mean()), "sweeps_H_tier2_mix": h["tier2_mix"]}
    out["pass"] = all(out["t1"][c]["pass"] for c in ("class1", "class2"))
    return out


def check_s2(rr: dict) -> dict:
    out = {}
    for tier in (1, 2):
        fr = per_molecule("formula_random@poolA", tier, "class2").set_index("molecule_id")["rr"].sort_index()
        s2 = rr[("S2", tier)]["class2"]
        out[f"t{tier}"] = {"merge_random_class2": reading(s2), "formula_random@poolA_class2": reading(fr), "merge_random_minus_formula_random": paired(s2, fr)}
    return out


def check_s0(rr: dict, groups: dict, tables: dict) -> dict:
    """S0 next to T4b's R1_mean rows (20/40/40): T4b's g 0.6 order and its tier-A order, the end-to-end S0 and S1, and the
    paired S0 - S1 against T4b's (g 0.6) - A on the groups where the two readings agree in kind."""
    doc = json.loads(TIERB.read_text())
    rows = doc["t4b_merge"]["settings"]["20/40/40"]["R1_mean"]
    g06 = next(r for r in rows if r["variant"] == "c" and r["param"] == 0.6)
    a = next(r for r in rows if r["variant"] == "A")
    t1 = {"class1": "class1", "class1_k1": "class1_k1"}
    s0, s1 = rr[("S0", 1)], rr[("S1", 1)]
    s0_2, s1_2 = rr[("S0", 2)], rr[("S1", 2)]
    g = groups[1]
    sub = lambda df, ids: df.loc[df.index.isin(ids)]  # noqa: E731
    e2e = {"t1_class1": r4(s0["class1"].mean()), "t1_class1_k1": r4(s0["class1_k1"].mean()),
           "t1_class2_would_be_A": r4(sub(s0, g["would_be_A"])["class2"].mean()), "t1_class2_would_be_B": r4(sub(s0, g["would_be_B"])["class2"].mean()),
           "t1_class2_all": r4(s0["class2"].mean()), "t2_class1": r4(s0_2["class1"].mean()), "t2_class2": r4(s0_2["class2"].mean())}
    t4b = {"t1_class1": g06["t1"]["class1"], "t1_class1_k1": g06["t1"]["class1_k1"], "t1_class2_would_be_A": g06["t1"]["class2_A"],
           "t1_class2_would_be_B": g06["t1"]["class2_B"], "t1_class2_all": g06["t1"]["class2_all"], "t2_class1": g06["t2"]["class1"], "t2_class2": g06["t2"]["class2"]}
    t4b_a = {"t1_class1": a["t1"]["class1"], "t1_class1_k1": a["t1"]["class1_k1"], "t1_class2_would_be_A": a["t1"]["class2_A"],
             "t1_class2_would_be_B": a["t1"]["class2_B"], "t1_class2_all": a["t1"]["class2_all"], "t2_class1": a["t2"]["class1"], "t2_class2": a["t2"]["class2"]}
    e2e_s1 = {"t1_class1": r4(s1["class1"].mean()), "t1_class1_k1": r4(s1["class1_k1"].mean()),
              "t1_class2_would_be_A": r4(sub(s1, g["would_be_A"])["class2"].mean()), "t1_class2_would_be_B": r4(sub(s1, g["would_be_B"])["class2"].mean()),
              "t1_class2_all": r4(s1["class2"].mean()), "t2_class1": r4(s1_2["class1"].mean()), "t2_class2": r4(s1_2["class2"].mean())}
    pd_e2e = {"t1_class1": paired(s0["class1"], s1["class1"]), "t1_class2_would_be_A": paired(sub(s0, g["would_be_A"])["class2"], sub(s1, g["would_be_A"])["class2"]),
              "t1_class2_would_be_B": paired(sub(s0, g["would_be_B"])["class2"], sub(s1, g["would_be_B"])["class2"]),
              "t2_class1": paired(s0_2["class1"], s1_2["class1"]), "t2_class2": paired(s0_2["class2"], s1_2["class2"])}
    nf1 = pd.DataFrame({c: t["rr"] for c, t in tables[1].items()})  # S1 without the fill: the feature table's reading
    nf2 = pd.DataFrame({c: t["rr"] for c, t in tables[2].items()})
    e2e_nf = {"t1_class1": r4(nf1["class1"].mean()), "t1_class1_k1": r4(nf1["class1_k1"].mean()),
              "t1_class2_would_be_A": r4(sub(nf1, g["would_be_A"])["class2"].mean()), "t1_class2_would_be_B": r4(sub(nf1, g["would_be_B"])["class2"].mean()),
              "t1_class2_all": r4(nf1["class2"].mean()), "t2_class1": r4(nf2["class1"].mean()), "t2_class2": r4(nf2["class2"].mean())}
    pd_nf = {"t1_class1": paired(s0["class1"], nf1["class1"]), "t1_class2_would_be_A": paired(sub(s0, g["would_be_A"])["class2"], sub(nf1, g["would_be_A"])["class2"]),
             "t1_class2_would_be_B": paired(sub(s0, g["would_be_B"])["class2"], sub(nf1, g["would_be_B"])["class2"]),
             "t2_class1": paired(s0_2["class1"], nf2["class1"]), "t2_class2": paired(s0_2["class2"], nf2["class2"])}
    pd_t4b = {"t1_class1": g06["t1_minus_A"]["class1"], "t1_class2_would_be_A": g06["t1_minus_A"]["class2_would_be_A"],
              "t1_class2_would_be_B": g06["t1_minus_A"]["class2_would_be_B"], "t2_class1": g06["t2_minus_A"]["class1"], "t2_class2": g06["t2_minus_A"]["class2"]}
    return {"reference": "results/merge/tierb/experiments.json t4b_merge.settings['20/40/40'].R1_mean, variants c 0.6 and A (cutoff 0.7)",
            "readings": {"S0 end to end (plain: the would-be-B answers are tier-A rows; S1 weights)": e2e,
                         "T4b g 0.6 (re-tiered: the would-be-B answers are tier-B rows; plain mean)": t4b,
                         "S1 end to end (plain)": e2e_s1, "S1 without the fill (the feature table, plain)": e2e_nf,
                         "T4b A (re-tiered: the would-be-B answers removed)": t4b_a},
            "paired_S0_minus_S1_end_to_end": pd_e2e, "paired_S0_minus_S1_without_fill": pd_nf, "paired_g06_minus_A_T4b": pd_t4b}


# ------------------------------------------------------------------------------------------------------------ the record

def build() -> dict:
    rr = {(s, tier): rr_table(label, tier) for s, label in LABELS.items() for tier in (1, 2)}
    groups = {tier: subsets(tier) for tier in (1, 2)}
    doc = {"labels": LABELS, "pairs": [f"{a} - {b}" for a, b in PAIRS], "mixes": {MIX_SHORT[k]: v for k, v in MIXES.items()}, "tiers": {}}
    for tier in (1, 2):
        td = {"methods": {}, "paired": {}}
        for s, label in LABELS.items():
            r = rr[(s, tier)]
            m = {"label": label, "conditions": {}, "mixes": {}, "subsets": {}}
            for c in CONDITIONS:
                sc = scores(label, tier, c)
                m["conditions"][c] = {"mrr": sc["mrr"], "ci95": sc["mrr_ci95"], "hit@1": r4(sc["hit@1"]), "hit@25": r4(sc["hit@25"]),
                                      "n": sc["n"], "slices": {k: {v: r4(g["mrr"]) for v, g in d.items() if g.get("n")} for k, d in sc["slices"].items() if k == "slice"}}
            for name, v in mix_values(r).items():
                m["mixes"][name] = reading(v)
            for gname, ids in groups[tier].items():
                if gname == "all":
                    continue
                sub = r.loc[r.index.isin(ids)]
                m["subsets"][gname] = {"n": int(len(sub)), "conditions": {c: r4(sub[c].mean()) for c in CONDITIONS},
                                       "mixes": {name: reading(v) for name, v in mix_values(sub).items()}}
            td["methods"][s] = m
        for a, b in PAIRS:
            ra, rb = rr[(a, tier)], rr[(b, tier)]
            p = {"conditions": {c: paired(ra[c], rb[c]) for c in CONDITIONS}}
            ma, mb = mix_values(ra), mix_values(rb)
            p["mixes"] = {name: paired(ma[name], mb[name]) for name in ma}
            if tier == 1:
                p["subsets"] = {}
                for gname in ("np", "linked"):
                    ids = groups[1][gname]
                    sa, sb = ra.loc[ra.index.isin(ids)], rb.loc[rb.index.isin(ids)]
                    p["subsets"][gname] = {"class1": paired(sa["class1"], sb["class1"]), "class2": paired(sa["class2"], sb["class2"]),
                                           "20/40/40": paired(mix_values(sa)["20/40/40"], mix_values(sb)["20/40/40"])}
            td["paired"][f"{a} - {b}"] = p
        doc["tiers"][f"t{tier}"] = td
    # class 3 above 0: molecules whose list holds an accepted candidate although the answer's key is forbidden (a tautomer under another key)
    doc["class3_molecules_found"] = {f"t{tier}": {s: int((rr[(s, tier)]["class3"] > 0).sum()) for s in LABELS} for tier in (1, 2)}
    tables = {tier: table_reading_s1(tier) for tier in (1, 2)}
    doc["checks"] = {"S1_against_feature_table": check_s1(rr, tables), "S2_against_formula_random": check_s2(rr), "S0_against_T4b": check_s0(rr, groups, tables)}
    doc["runs"] = json.loads(RUNS.read_text()) if RUNS.exists() else {}
    return doc


# ------------------------------------------------------------------------------------------------------------ the tables

def f3(x) -> str:
    return f"{x:.3f}"


def fci(v: dict) -> str:
    return f"{v['mrr']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"


def fd(v: dict) -> str:
    return f"{v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"


def tables(doc: dict) -> str:
    out = []
    names = {"S0": "S0 `merge` (A+B)", "S1": "S1 `merge_tierA`", "S3": "S3 `merge_nolib` (A+B)", "S2": "S2 `merge_random`"}
    for tier in (1, 2):
        td = doc["tiers"][f"t{tier}"]
        out.append(f"**Tier {tier}** (MRR@25 with the 95 % bootstrap interval):\n")
        out.append("| method | " + " | ".join(CONDITIONS) + " |")
        out.append("|---|" + "---|" * len(CONDITIONS))
        for s in ("S0", "S1", "S3", "S2"):
            m = td["methods"][s]
            out.append(f"| {names[s]} | " + " | ".join(fci(m["conditions"][c]) for c in CONDITIONS) + " |")
        out.append("")
        out.append(f"Tier {tier}, the mixes (class 1 read as `class1`, interval a bootstrap over molecules):\n")
        out.append("| method | " + " | ".join(MIX_SHORT.values()) + " |")
        out.append("|---|" + "---|" * len(MIX_SHORT))
        for s in ("S0", "S1", "S3", "S2"):
            m = td["methods"][s]
            out.append(f"| {names[s]} | " + " | ".join(fci(m["mixes"][k]) for k in MIX_SHORT.values()) + " |")
        out.append("")
    t1 = doc["tiers"]["t1"]
    for gname, title in (("np", "the np slice"), ("linked", "the biology-linked subset")):
        n = t1["methods"]["S0"]["subsets"][gname]["n"]
        out.append(f"Tier 1, {title} ({n} molecules):\n")
        out.append("| method | " + " | ".join(CONDITIONS) + " | 20/40/40 | even |")
        out.append("|---|" + "---|" * (len(CONDITIONS) + 2))
        for s in ("S0", "S1", "S3", "S2"):
            g = t1["methods"][s]["subsets"][gname]
            out.append(f"| {names[s]} | " + " | ".join(f3(g["conditions"][c]) for c in CONDITIONS) + f" | {fci(g['mixes']['20/40/40'])} | {fci(g['mixes']['even'])} |")
        out.append("")
    out.append("The paired differences (first minus second, 95 % interval, 1,000 resamples):\n")
    out.append("| difference | tier | class1 | class1_k1 | class2 | class3 | even | 50/30/20 | 20/40/40 | 60/40/0 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for pair in doc["pairs"]:
        for tier in (1, 2):
            p = doc["tiers"][f"t{tier}"]["paired"][pair]
            out.append(f"| {pair} | {tier} | " + " | ".join(fd(p["conditions"][c]) for c in ("class1", "class1_k1", "class2", "class3"))
                       + " | " + " | ".join(fd(p["mixes"][k]) for k in MIX_SHORT.values()) + " |")
    out.append("")
    out.append("Tier 1's np slice and linked subset, paired:\n")
    out.append("| difference | np class1 | np class2 | np 20/40/40 | linked class1 | linked class2 | linked 20/40/40 |")
    out.append("|---|---|---|---|---|---|---|")
    for pair in doc["pairs"]:
        p = t1["paired"][pair]["subsets"]
        out.append(f"| {pair} | " + " | ".join(fd(p[g][k]) for g in ("np", "linked") for k in ("class1", "class2", "20/40/40")) + " |")
    out.append("")
    # the checks
    c1 = doc["checks"]["S1_against_feature_table"]
    out.append("The check of S1 against the feature table (the fill's part is from the molecules whose table holds no accepted candidate; tier 2 is an addition):\n")
    out.append("| tier, condition | end to end | table (sweeps H) | table recomputed | difference | the fill's part | the rest | molecules differing (by the fill / otherwise) | the rest within 0.005 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for tier in (1, 2):
        for c, v in c1[f"t{tier}"].items():
            ref = f"{v['sweeps_H']:.4f}" if v["sweeps_H"] is not None else "-"
            out.append(f"| t{tier} {c} | {v['end_to_end']:.4f} | {ref} | {v['table_recomputed']:.4f} | {v['difference']:+.4f} | {v['fill_part']:+.4f} | {v['rest']:+.4f} | "
                       f"{v['molecules_differing']} ({v['molecules_gained_by_fill']} / {v['molecules_differing_otherwise']}) | {'yes' if v['pass'] else 'no'} |")
    m = c1["t2_table_mix_20/40/40"]
    out.append(f"\nTier 2's table reading at the 20/40/40 mix (class 3 as 0): {m['recomputed']:.4f}, sweeps H's tier2_mix {m['sweeps_H_tier2_mix']:.4f}.\n")
    c2 = doc["checks"]["S2_against_formula_random"]
    out.append("The check of S2 against `formula_random@poolA` (class 2):\n")
    out.append("| tier | merge_random | formula_random@poolA | paired difference |")
    out.append("|---|---|---|---|")
    for tier in (1, 2):
        v = c2[f"t{tier}"]
        out.append(f"| {tier} | {fci(v['merge_random_class2'])} | {fci(v['formula_random@poolA_class2'])} | {fd(v['merge_random_minus_formula_random'])} |")
    out.append("")
    c0 = doc["checks"]["S0_against_T4b"]
    keys = ("t1_class1", "t1_class1_k1", "t1_class2_would_be_A", "t1_class2_would_be_B", "t1_class2_all", "t2_class1", "t2_class2")
    out.append("S0 next to the tier-B evaluation's T4b (R1_mean, 20/40/40, cutoff 0.7):\n")
    out.append("| reading | " + " | ".join(k.replace("_", " ") for k in keys) + " |")
    out.append("|---|" + "---|" * len(keys))
    for name, v in c0["readings"].items():
        out.append(f"| {name} | " + " | ".join(f"{v[k]:.4f}" for k in keys) + " |")
    out.append("")
    out.append("| paired | " + " | ".join(k.replace("_", " ") for k in c0["paired_S0_minus_S1_end_to_end"]) + " |")
    out.append("|---|" + "---|" * len(c0["paired_S0_minus_S1_end_to_end"]))
    out.append("| S0 − S1, end to end | " + " | ".join(fd(v) for v in c0["paired_S0_minus_S1_end_to_end"].values()) + " |")
    out.append("| S0 − S1 without the fill | " + " | ".join(fd(v) for v in c0["paired_S0_minus_S1_without_fill"].values()) + " |")
    out.append("| T4b g 0.6 − A | " + " | ".join(f"{v['difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for v in c0["paired_g06_minus_A_T4b"].values()) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", action="store_true")
    args = ap.parse_args()
    if args.tables:
        print(tables(json.loads(OUT.read_text())))
        return
    doc = build()
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["checks"], indent=1))


if __name__ == "__main__":
    main()
