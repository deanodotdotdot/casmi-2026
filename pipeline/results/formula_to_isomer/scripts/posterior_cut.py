"""The lookup's posterior over a molecule's formulas (pipeline/formula_to_isomer/posterior.py), read on the evaluation
datasets: the fit of its scale A, the confidence it gives the stage, and the cut by share against the fixed cut.

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py fit     # folds 0-4: posterior_cut.json
  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py check   # the external-check fold, with the shipped values: posterior_cut_external.json
  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py render  # posterior_cut.md from the two records
      [--runs build/evaluation_runs] [--evaluation build/evaluation] [--index build/formula_to_isomer/index] [--view up_to_3_spectra]

It reads, per dataset, the scoring stage's output of the evaluation run (<runs>/<dataset>/<view>/formula_rank, written
by pipeline/results/evaluation/scripts/pipeline_readings.py) through the stage's own `read` and `cut`, so every figure
is the stage's arithmetic, and the judge-side tables of the evaluation build (population, answers) for the answer's
formula and the folds. This script and recall.py are the package's only readers of answers.

  fit     molecules of folds 0 to 4 only. A by maximum likelihood (the log posterior of the answer's formula), each
          dataset group weighted equally; A fitted on each group alone and with each fold left out; the share
          threshold at which the cut by share hands on as many candidates in all as the fixed cut of 20; recall of the
          answer's formula against the candidates handed on, per cut; the confidence against what happened.
  check   the external-check fold (CASMI 2022, CASMI 2017, and the few molecules of the other sets held with them),
          read with the shipped A and MIN_SHARE and nothing fitted. It refuses to run twice (--again overrides).

A molecule counts in every denominator, with or without a scored formula. "Handed on" is about the answer's formula:
on these datasets a formula handed on always brings the answer with it (the index holds every enrolled structure).
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import BUILD as EVALUATION  # noqa: E402
from pipeline.evaluation import DATASETS, catalog  # noqa: E402
from pipeline.formula_to_isomer import INDEX_DIR, RESULTS, ROOT  # noqa: E402
from pipeline.formula_to_isomer import posterior as post  # noqa: E402
from pipeline.formula_to_isomer import stage as S  # noqa: E402
from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.formula_to_isomer.structures import neutral_form  # noqa: E402

VIEW = "up_to_3_spectra"
EXTERNAL = "external_check"
GROUPS = {"enveda_natural_products": "timsTOF natural products (Enveda, TIMS Bench)", "timsbench_plant_standards": "timsTOF natural products (Enveda, TIMS Bench)",
          "public_natural_products": "public natural products", "gnps_timstof_stress": "GNPS timsTOF uploads", "casmi2022_transfer": "CASMI 2022", "casmi2017": "CASMI 2017"}
FIXED = (10, 20, 30, 50, 100)
BINS = ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.97), (0.97, 0.995), (0.995, 1.0000001))


def load(runs: Path, evaluation: Path, idx: Index, view: str, external: bool) -> dict:
    """Every molecule of the fold selection, and its scored formulas as the stage reads them: one frame of molecules
    (their code is their row) and the stage's row arrays, molecule by molecule."""
    frames, rows, offset = [], {k: [] for k in ("code", "llr", "n")}, 0
    answer_rows = []
    for ds in DATASETS:
        pop = catalog.population(ds, evaluation)
        pop = pop[pop.in_primary_denominator]
        pop = pop[(pop.fold.astype(str) == EXTERNAL) == external].sort_values("case_id")
        if not len(pop):
            continue
        ans = catalog.answers(ds, evaluation)
        ans = ans[ans.case_id.isin(set(pop.case_id))]
        fkeys = {}
        for c, smi in zip(ans.case_id, ans.answer_smiles):
            f = neutral_form(smi)
            if not f.drop:
                fkeys.setdefault(c, set()).add(f.formula_key)
        t = S.read(runs / ds / view / "formula_rank", idx)
        position = {m: i for i, m in enumerate(pop.case_id)}
        keep = np.array([m in position for m in t["mid"]], bool)
        code = np.array([position[m] for m in t["mid"][keep]], np.int64)
        fk = t["fk"][keep]
        is_answer = np.array([int(k) in fkeys.get(m, ()) for m, k in zip(t["mid"][keep], fk)], bool) & (t["n"][keep] > 0)
        first = np.full(len(pop), -1, np.int64)
        where = np.flatnonzero(is_answer)[::-1]
        first[code[where]] = where + sum(len(x) for x in rows["code"])  # the best-placed formula of an accepted answer, as a global row
        answer_rows.append(first)
        rows["code"].append(code + offset)
        rows["llr"].append(t["llr"][keep])
        rows["n"].append(t["n"][keep])
        frames.append(pd.DataFrame({"dataset": ds, "group": GROUPS[ds], "case_id": pop.case_id.to_numpy(), "fold": pop.fold.astype(str).to_numpy(),
                                    "reachable": pop.structure_availability.eq("independently_available").to_numpy()}))
        offset += len(pop)
    m = pd.concat(frames, ignore_index=True)
    out = {"molecules": m, "answer_row": np.concatenate(answer_rows), **{k: np.concatenate(v) for k, v in rows.items()}}
    if (np.diff(out["code"]) < 0).any():
        raise RuntimeError("the rows are not grouped by molecule")
    return out


def fit_a(d: dict, weight: np.ndarray) -> float:
    """A by maximum likelihood: the weighted mean log posterior of the answer's formula, over the molecules whose
    answer's formula has a score and an entry."""
    from scipy.optimize import minimize_scalar
    use = d["answer_row"] >= 0
    w = weight[use] / weight[use].sum()
    rows = d["answer_row"][use]

    def nll(a):
        return -float((w * np.log(np.maximum(post.posterior(d["code"], d["llr"], d["n"], a)[rows], 1e-300))).sum())
    return float(minimize_scalar(nll, bounds=(0.05, 40.0), method="bounded", options={"xatol": 1e-4}).x)


def balanced(m: pd.DataFrame, select: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Per molecule: 1 / (its group's selected molecules that take part), so that each group weighs the same."""
    w = np.zeros(len(m))
    for g in m.group.unique():
        s = select & use & (m.group == g).to_numpy()
        if s.any():
            w[s] = 1.0 / s.sum()
    return w


def made(d: dict, top: int, rule: str, min_share: float = post.MIN_SHARE, scale=post.A) -> dict:
    n_mol = len(d["molecules"])
    c = S.cut(d["code"], d["n"], d["llr"], top, rule, min_share, scale)
    hit = np.zeros(n_mol, bool)
    ok = d["answer_row"] >= 0
    hit[ok] = c["taken"][d["answer_row"][ok]]
    return {"hit": hit, "formulas": np.bincount(d["code"], weights=c["taken"], minlength=n_mol),
            "candidates": np.bincount(d["code"], weights=np.where(c["taken"], d["n"], 0), minlength=n_mol),
            "confidence": post.confidence(d["code"], c["posterior"], c["taken"], n_mol)}


def reading(d: dict, x: dict, select: np.ndarray | None = None) -> dict:
    m = d["molecules"]
    s = np.ones(len(m), bool) if select is None else select

    def one(sel):
        return {"molecules": int(sel.sum()), "answer_formula_handed_on": round(float(x["hit"][sel].mean()), 4), "formulas_mean": round(float(x["formulas"][sel].mean()), 2),
                "formulas_p90": float(np.percentile(x["formulas"][sel], 90)), "candidates_mean": round(float(x["candidates"][sel].mean()), 1),
                "candidates_median": float(np.median(x["candidates"][sel])), "candidates_p90": float(np.percentile(x["candidates"][sel], 90)),
                "candidates_max": float(x["candidates"][sel].max())}
    return {**one(s), "by_dataset": {ds: one(s & (m.dataset == ds).to_numpy()) for ds in m.dataset.unique() if (s & (m.dataset == ds).to_numpy()).any()},
            "reachable_only": one(s & m.reachable.to_numpy())}


def auc(y: np.ndarray, p: np.ndarray):
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(y, p)), 4) if len(set(y.tolist())) == 2 else None


def confidence_reading(d: dict, x: dict, select: np.ndarray | None = None) -> dict:
    m = d["molecules"]
    s = np.ones(len(m), bool) if select is None else select
    y, p = x["hit"], x["confidence"]
    bins = []
    for lo, hi in BINS:
        b = s & (p >= lo) & (p < hi)
        if b.any():
            bins.append({"from": lo, "to": min(hi, 1.0), "molecules": int(b.sum()), "handed_on": round(float(y[b].mean()), 4), "mean_confidence": round(float(p[b].mean()), 4)})
    return {"molecules": int(s.sum()), "auc": auc(y[s], p[s]), "handed_on": round(float(y[s].mean()), 4), "mean_confidence": round(float(p[s].mean()), 4), "bins": bins,
            "by_dataset": {ds: {"molecules": int(q.sum()), "auc": auc(y[q], p[q]), "handed_on": round(float(y[q].mean()), 4), "mean_confidence": round(float(p[q].mean()), 4)}
                           for ds in m.dataset.unique() for q in [s & (m.dataset == ds).to_numpy()] if q.any()}}


def match_budget(d: dict, target: float, scale: float, top: int = post.TOP_SHARE) -> float:
    """The share threshold at which the cut by share hands on `target` candidates per molecule on average."""
    lo, hi = -9.0, -1.0  # log10 of the threshold; the candidates fall as it rises
    for _ in range(40):
        mid = (lo + hi) / 2
        if made(d, top, "share", 10.0 ** mid, scale)["candidates"].mean() > target:
            lo = mid
        else:
            hi = mid
    return 10.0 ** ((lo + hi) / 2)


def two_figures(x: float) -> float:
    return float(f"{x:.1e}")


def fit(a) -> None:
    idx = Index(a.index)
    d = load(Path(a.runs), Path(a.evaluation), idx, a.view, external=False)
    m = d["molecules"]
    n_mol = len(m)
    use = d["answer_row"] >= 0
    everyone = np.ones(n_mol, bool)
    a_all = fit_a(d, balanced(m, everyone, use))
    a_pooled = fit_a(d, use.astype(float))
    a_group = {g: round(fit_a(d, ((m.group == g).to_numpy() & use).astype(float)), 3) for g in m.group.unique()}
    a_fold = {k: fit_a(d, balanced(m, (m.fold != k).to_numpy(), use)) for k in sorted(m.fold.unique())}
    a_left_out = {g: fit_a(d, balanced(m, (m.group != g).to_numpy(), use)) for g in m.group.unique()}
    shipped_a = round(a_all, 1)
    fixed = {n: made(d, n, "top", scale=shipped_a) for n in FIXED}
    exact = match_budget(d, float(fixed[S.TOP]["candidates"].mean()), shipped_a)
    shipped_share = two_figures(exact)
    share = {f"{t:g}": made(d, post.TOP_SHARE, "share", t, shipped_a) for t in sorted({shipped_share, two_figures(shipped_share * 10), two_figures(shipped_share * 3),
                                                                                       two_figures(shipped_share / 3), two_figures(shipped_share / 10)}, reverse=True)}
    # the confidence, with A from the other folds (and from the other groups), under the fixed cut of 20
    scale_fold = np.array([a_fold[k] for k in m.fold])[d["code"]]
    scale_left = np.array([a_left_out[g] for g in m.group])[d["code"]]
    by_fold, by_group = made(d, S.TOP, "top", scale=scale_fold), made(d, S.TOP, "top", scale=scale_left)
    sens = {}
    for alt in (3.0, 4.0, 5.0, 6.5):
        t = match_budget(d, float(fixed[S.TOP]["candidates"].mean()), alt)
        sens[f"{alt:g}"] = {"min_share_at_the_same_candidates": float(f"{t:.3e}"), **{k: v for k, v in reading(d, made(d, post.TOP_SHARE, "share", t, alt)).items() if k != "by_dataset"}}
    place = np.full(n_mol, np.nan)  # the answer's formula's place among its molecule's scored formulas with an entry
    rank = S.walk(d["code"], d["n"] > 0, 10 ** 9)[2]
    place[use] = rank[d["answer_row"][use]]
    record = {
        "what": "the lookup's posterior over a molecule's formulas: the fit of A, the confidence, and the cut by share against the fixed cut",
        "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "view": a.view, "runs": str(a.runs), "evaluation": str(a.evaluation),
        "evaluation_build": catalog.index(a.evaluation)["current"], "index": {"path": str(idx.path), "rows": idx.record["counts"]["rows"], "git_commit": idx.record["git_commit"]},
        "folds": "0 to 4; the external-check fold is not read", "molecules": int(n_mol), "by_dataset": m.dataset.value_counts().sort_index().to_dict(),
        "groups": {g: int((m.group == g).sum()) for g in m.group.unique()},
        "answer_formula": {"scored_with_an_entry": round(float(use.mean()), 4), "first": round(float((place == 1).mean()), 4), "in_the_20": round(float((place <= 20).mean()), 4),
                           "at_21_to_50": round(float(((place > 20) & (place <= 50)).mean()), 4), "at_51_to_100": round(float(((place > 50) & (place <= 100)).mean()), 4),
                           "beyond_100": round(float((place > 100).mean()), 4), "not_scored": round(float((~use).mean()), 4)},
        "fit": {"model": "posterior(f) proportional to n(f) * exp(A * llr(f)) over the molecule's scored formulas with an entry",
                "objective": "the mean log posterior of the answer's formula; each dataset group weighted equally",
                "A": round(a_all, 4), "A_shipped": shipped_a, "A_every_molecule_weighted_equally": round(a_pooled, 4), "A_on_one_group_alone": a_group,
                "A_with_a_fold_left_out": {k: round(v, 4) for k, v in a_fold.items()}, "A_with_a_group_left_out": {g: round(v, 4) for g, v in a_left_out.items()}},
        "min_share": {"rule": f"the threshold at which the cut by share (at most {post.TOP_SHARE} formulas) hands on as many candidates in all as the fixed cut of {S.TOP}",
                      "exact": float(f"{exact:.4e}"), "shipped": shipped_share},
        "cuts": {"fixed": {str(n): reading(d, x) for n, x in fixed.items()}, "share": {t: reading(d, x) for t, x in share.items()},
                 "share_at_other_A": sens},
        "confidence": {"fixed_20_A_from_the_other_folds": confidence_reading(d, by_fold), "fixed_20_A_from_the_other_groups": confidence_reading(d, by_group),
                       "fixed_20_shipped_A": confidence_reading(d, fixed[S.TOP]), "share_shipped": confidence_reading(d, share[f"{shipped_share:g}"])}}
    (RESULTS / "posterior_cut.json").write_text(json.dumps(record, indent=1) + "\n")
    f20, sh = record["cuts"]["fixed"]["20"], record["cuts"]["share"][f"{shipped_share:g}"]
    print(f"{n_mol:,} molecules; A {a_all:.3f} (shipped {shipped_a}); by group {a_group}; min_share {exact:.3e} (shipped {shipped_share:g})")
    print(f"the first 20: handed on {f20['answer_formula_handed_on']:.1%}, {f20['candidates_mean']:,.0f} candidates a molecule; "
          f"the cut by share: {sh['answer_formula_handed_on']:.1%}, {sh['candidates_mean']:,.0f}")
    c = record["confidence"]["fixed_20_A_from_the_other_folds"]
    print(f"confidence under the first 20 (A from the other folds): AUC {c['auc']}, handed on {c['handed_on']:.1%}, mean confidence {c['mean_confidence']:.1%}")
    if (post.A, post.MIN_SHARE) != (shipped_a, shipped_share):
        print(f"posterior.py ships A = {post.A} and MIN_SHARE = {post.MIN_SHARE}; this fit gives {shipped_a} and {shipped_share:g}: update it and its PROVENANCE")


def check(a) -> None:
    out = RESULTS / "posterior_cut_external.json"
    if out.exists() and not a.again:
        raise SystemExit(f"{out} exists: the external check was read already. It is read once per finished candidate; --again overrides")
    idx = Index(a.index)
    d = load(Path(a.runs), Path(a.evaluation), idx, a.view, external=True)
    m = d["molecules"]
    top20, share = made(d, S.TOP, "top"), made(d, post.TOP_SHARE, "share")
    record = {"what": "the external-check fold read with the shipped posterior and cut by share; nothing fitted or chosen on it",
              "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "view": a.view, "A": post.A, "min_share": post.MIN_SHARE, "top_share": post.TOP_SHARE,
              "provenance": post.PROVENANCE, "molecules": int(len(m)), "by_dataset": m.dataset.value_counts().sort_index().to_dict(),
              "cuts": {"fixed_20": reading(d, top20), "fixed_50": reading(d, made(d, 50, "top")), "fixed_100": reading(d, made(d, 100, "top")), "share": reading(d, share)},
              "confidence": {"fixed_20": confidence_reading(d, top20), "share": confidence_reading(d, share)}}
    out.write_text(json.dumps(record, indent=1) + "\n")
    for k, v in record["cuts"].items():
        print(f"{k:10s} handed on {v['answer_formula_handed_on']:.1%}  candidates mean {v['candidates_mean']:,.0f} median {v['candidates_median']:,.0f}  "
              + "  ".join(f"{ds[:10]} {x['answer_formula_handed_on']:.1%}" for ds, x in v["by_dataset"].items() if x["molecules"] >= 50))
    c = record["confidence"]["fixed_20"]
    print(f"confidence under the first 20: AUC {c['auc']}, handed on {c['handed_on']:.1%}, mean confidence {c['mean_confidence']:.1%}")


def render(_a) -> None:
    r = json.loads((RESULTS / "posterior_cut.json").read_text())
    e = json.loads((RESULTS / "posterior_cut_external.json").read_text()) if (RESULTS / "posterior_cut_external.json").exists() else None
    pct = lambda v: "-" if v is None else f"{100 * v:.1f} %"  # noqa: E731
    num = lambda v: f"{v:,.0f}"  # noqa: E731
    names = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards", "public_natural_products": "Public natural products",
             "gnps_timstof_stress": "GNPS timsTOF stress", "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}
    f, af = r["fit"], r["answer_formula"]
    shipped = f"{r['min_share']['shipped']:g}"
    L = ["# The lookup's posterior, its confidence and the cut by share", "",
         f"{r['date']}. Written by `scripts/posterior_cut.py render` from [`posterior_cut.json`](posterior_cut.json)"
         + (" and [`posterior_cut_external.json`](posterior_cut_external.json)" if e else "") + ", so every figure is the records'.",
         "The model and the code: [`pipeline/formula_to_isomer/posterior.py`](../../formula_to_isomer/posterior.py); the stage's page:",
         "[pipeline/formula_to_isomer](../../formula_to_isomer/README.md).", "",
         "## What was read", "",
         f"- **The molecules**: the {r['molecules']:,} molecules of folds 0 to 4 of the [evaluation datasets](../evaluation/README.md) (build `{r['evaluation_build']}`), in the",
         f"  three-spectrum view: " + ", ".join(f"{names[k]} {v:,}" for k, v in r["by_dataset"].items()) + ". The external-check fold is read once, at the end.",
         "- **The runs**: each dataset's scoring-stage output of the [pipeline's reading of 11 November 2026](../evaluation/pipeline_readings/submitted_2026-11-11/pipeline_readings.md), read through the stage's own",
         "  `read` and `cut`. Nothing was run again.",
         "- **The target**: is the answer's formula among the formulas handed on? On these datasets a formula handed on always brings the answer with it.",
         "- **Every molecule counts** in every denominator, with or without a scored formula.", "",
         "## Where the answer's formula is", "",
         "Its place among its molecule's scored formulas that have a known structure, in the scorer's order:", "",
         "| first | in the 20 | at 21 to 50 | at 51 to 100 | beyond 100 | not scored at all |", "|---:|---:|---:|---:|---:|---:|",
         f"| {pct(af['first'])} | {pct(af['in_the_20'])} | {pct(af['at_21_to_50'])} | {pct(af['at_51_to_100'])} | {pct(af['beyond_100'])} | {pct(af['not_scored'])} |", "",
         f"The fixed cut of 20 loses {pct(1 - af['in_the_20'])} of the answers. {pct(af['at_21_to_50'] + af['at_51_to_100'])} sit between places 21 and 100: a deeper cut reaches them.",
         f"{pct(af['not_scored'])} have no score at all (the enumerator did not write the formula, or the molecule has no usable spectrum): no cut reaches those.", "",
         "## The posterior", "",
         "`posterior(f) = n(f) · exp(A · llr(f))`, normalised over the molecule's scored formulas with a known structure. `n(f)` is the number of known",
         "structures filed under the formula: every known structure is equally likely before the spectra are read. `A` is the one fitted number.", "",
         f"- **A = {f['A']:.2f}**, shipped as **{f['A_shipped']}**: the maximum of the mean log posterior of the answer's formula, each dataset group weighted equally.",
         "- On one group alone: " + "; ".join(f"{g} {v:.2f}" for g, v in f["A_on_one_group_alone"].items()) + ".",
         f"- With every molecule weighted equally: {f['A_every_molecule_weighted_equally']:.2f} (the GNPS uploads are {pct(r['groups']['GNPS timsTOF uploads'] / r['molecules'])} of the molecules).",
         "- With one fold left out: " + ", ".join(f"{v:.2f}" for v in f["A_with_a_fold_left_out"].values()) + ".",
         "- **The groups do not agree on A.** Clean spectra with exact precursors want a sharper posterior than the GNPS uploads. The shipped value sits",
         "  between them; the confidence below is therefore too low on the clean sets and too high on the uploads.", "",
         "## The cut by share against the fixed cut", "",
         "The cut by share hands on a formula while the posterior of one of its structures is at least `min_share`: the first formula always, at most",
         f"{post.TOP_SHARE}. **min_share = {shipped}** is the threshold at which it hands on as many candidates in all as the fixed cut of 20 (exactly: {r['min_share']['exact']:.2e}).", "",
         "| cut | answer's formula handed on | formulas per molecule (mean) | (p90) | candidates per molecule (mean) | (median) | (p90) |", "|---|---:|---:|---:|---:|---:|---:|"]
    row = lambda lab, v: f"| {lab} | {pct(v['answer_formula_handed_on'])} | {v['formulas_mean']:.1f} | {v['formulas_p90']:.0f} | {num(v['candidates_mean'])} | {num(v['candidates_median'])} | {num(v['candidates_p90'])} |"  # noqa: E731
    for n, v in r["cuts"]["fixed"].items():
        L.append(row(f"the first {n}" + (" (the stage's default)" if n == str(S.TOP) else ""), v))
    for t, v in r["cuts"]["share"].items():
        L.append(row(f"**by share, min_share {t}**" if t == shipped else f"by share, min_share {t}", v))
    f20, sh = r["cuts"]["fixed"][str(S.TOP)], r["cuts"]["share"][shipped]
    L += ["", f"At the same number of candidates the cut by share hands on the answer's formula for **{pct(sh['answer_formula_handed_on'])}** of the molecules, the fixed cut for",
          f"**{pct(f20['answer_formula_handed_on'])}**. It gives few formulas where the scorer is decisive and up to {post.TOP_SHARE} where the scores are flat.", "",
          "By dataset (the answer's formula handed on; candidates per molecule, median):", "",
          "| dataset | molecules | the first 20 | candidates | by share | candidates | the first 100 | candidates |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    f100 = r["cuts"]["fixed"]["100"]
    for ds, v in f20["by_dataset"].items():
        s_, h_ = sh["by_dataset"][ds], f100["by_dataset"][ds]
        L.append(f"| {names[ds]} | {v['molecules']:,} | {pct(v['answer_formula_handed_on'])} | {num(v['candidates_median'])} | {pct(s_['answer_formula_handed_on'])} | {num(s_['candidates_median'])} | "
                 f"{pct(h_['answer_formula_handed_on'])} | {num(h_['candidates_median'])} |")
    v, s_ = f20["reachable_only"], sh["reachable_only"]
    L += ["", f"Over the {v['molecules']:,} molecules whose structure a database other than the spectral libraries holds (what the hidden test can hold): "
          f"{pct(v['answer_formula_handed_on'])} under the first 20, {pct(s_['answer_formula_handed_on'])} by share.", "",
          "**The cut does not depend much on A.** With the threshold set again to the same number of candidates:", "",
          "| A | min_share at the same candidates | answer's formula handed on |", "|---:|---:|---:|"]
    for alt, v in r["cuts"]["share_at_other_A"].items():
        L.append(f"| {alt} | {v['min_share_at_the_same_candidates']:.1e} | {pct(v['answer_formula_handed_on'])} |")
    c, g, cs = r["confidence"]["fixed_20_A_from_the_other_folds"], r["confidence"]["fixed_20_A_from_the_other_groups"], r["confidence"]["share_shipped"]
    L += ["", "## The confidence", "",
          "A molecule's confidence is the posterior on the formulas handed on. It is read here under the fixed cut of 20, with A fitted without the molecule's fold.", "",
          f"- **It ranks the molecules**: AUC {c['auc']:.3f} for \"the answer's formula is handed on\" ("
          + ", ".join(f"{names[ds]} {v['auc']:.3f}" for ds, v in c["by_dataset"].items() if v["auc"] is not None) + ").",
          f"- **It is close to a probability on the whole**: the answer's formula is handed on for {pct(c['handed_on'])} of the molecules, and the mean confidence is {pct(c['mean_confidence'])}.", "",
          "| confidence | molecules | answer's formula handed on | mean confidence |", "|---|---:|---:|---:|"]
    for b in c["bins"]:
        L.append(f"| {b['from']:.3g} to {b['to']:.3g} | {b['molecules']:,} | {pct(b['handed_on'])} | {pct(b['mean_confidence'])} |")
    L += ["", f"The highest bin stops short of its confidence because {pct(af['not_scored'])} of the answers have no score: the posterior is over the scored formulas, and it",
          "cannot see a formula that is not there.", "",
          "**By dataset it is off in level**, the price of one A for unlike spectra. With A fitted without the dataset's own group:", "",
          "| dataset | molecules | answer's formula handed on | mean confidence | AUC |", "|---|---:|---:|---:|---:|"]
    for ds, v in g["by_dataset"].items():
        L.append(f"| {names[ds]} | {v['molecules']:,} | {pct(v['handed_on'])} | {pct(v['mean_confidence'])} | {'-' if v['auc'] is None else format(v['auc'], '.3f')} |")
    L += ["", f"**Under the cut by share the confidence says little** (AUC {cs['auc']:.3f}): the cut has already spent it. What it still misses is mostly the answers",
          "without a score, which the posterior does not see.", ""]
    if e:
        x20, xs, x100 = e["cuts"]["fixed_20"], e["cuts"]["share"], e["cuts"]["fixed_100"]
        ce = e["confidence"]["fixed_20"]
        L += ["## The external check", "",
              f"Read once, on {e['date']}, with the shipped A = {e['A']} and min_share = {e['min_share']:g}; nothing was fitted or chosen on it. {e['molecules']:,} molecules: "
              + ", ".join(f"{names[k]} {v:,}" for k, v in e["by_dataset"].items()) + ".", "",
              "| cut | answer's formula handed on | candidates per molecule (mean) | (median) | " + " | ".join(names[ds] for ds, v in x20["by_dataset"].items() if v["molecules"] >= 50) + " |",
              "|---|---:|---:|---:|" + "---:|" * sum(v["molecules"] >= 50 for v in x20["by_dataset"].values())]
        for lab, v in (("the first 20", x20), ("the first 50", e["cuts"]["fixed_50"]), ("the first 100", x100), ("**by share**", xs)):
            L.append(f"| {lab} | {pct(v['answer_formula_handed_on'])} | {num(v['candidates_mean'])} | {num(v['candidates_median'])} | "
                     + " | ".join(pct(x["answer_formula_handed_on"]) for ds, x in v["by_dataset"].items() if x["molecules"] >= 50) + " |")
        L += ["", f"The confidence under the fixed cut of 20: AUC {ce['auc']:.3f}; the answer's formula handed on for {pct(ce['handed_on'])}, mean confidence {pct(ce['mean_confidence'])}.", "",
              "| confidence | molecules | answer's formula handed on | mean confidence |", "|---|---:|---:|---:|"]
        for b in ce["bins"]:
            L.append(f"| {b['from']:.3g} to {b['to']:.3g} | {b['molecules']:,} | {pct(b['handed_on'])} | {pct(b['mean_confidence'])} |")
        L.append("")
    tr = RESULTS / "cut_through_ranking.json"
    if tr.exists():
        t = json.loads(tr.read_text())
        L += ["## Through the ranking stage", "",
              "The lookup's reading above counts formulas. This one asks what the ranking stage, unchanged, makes of the candidates: the isomer stage is run with",
              "`--cut share` on each dataset's scores and the ranking stage with the library off on its candidates; the fixed cut's side is the evaluation run's own",
              "output. Folds 0 to 4; MRR@25 over every molecule, the difference paired by molecule with its 95 % interval",
              "([`cut_through_ranking.json`](cut_through_ranking.json), `scripts/cut_through_ranking.py`).", "",
              "| dataset | molecules | candidates per molecule (mean): first 20 | by share | tier | MRR@25: first 20 | by share | difference | hit@25: first 20 | by share | hit@100: first 20 | by share |",
              "|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|"]
        for ds, v in t["readings"].items():
            for key, lab in (("tier_0", "0"), ("tier_1", "1")):
                if key not in v:
                    continue
                for sub, tag in (("all", ""), ("never_seen_by_the_ranker", ", molecules the ranker never saw")):
                    x = v[key].get(sub)
                    if not x or (sub != "all" and x["molecules"] == v[key]["all"]["molecules"]):
                        continue
                    L.append(f"| {names[ds]}{tag} | {x['molecules']:,} | {num(v['candidates_mean']['fixed_20']) if sub == 'all' else ''} | {num(v['candidates_mean']['share']) if sub == 'all' else ''} | {lab} | "
                             f"{x['fixed_20']['mrr@25']:.3f} | {x['share']['mrr@25']:.3f} | {x['mrr_share_minus_fixed']:+.3f} [{x['interval_95'][0]:+.3f}, {x['interval_95'][1]:+.3f}] | "
                             f"{pct(x['fixed_20']['hit@25'])} | {pct(x['share']['hit@25'])} | {pct(x['fixed_20']['hit@100'])} | {pct(x['share']['hit@100'])} |")
        L += ["", "Tier 1's figures on molecules the archived ranker was trained on are in-sample for that ranker ([the evaluation page](../evaluation/pipeline_readings.md));",
              "the rows over the molecules it never saw are the ones to read. The ranking stage's weights were fitted on lists cut at 20 and are not refitted here.", ""]
    rf, rx = RESULTS / "refit_share.json", RESULTS / "refit_share_external.json"
    if rf.exists():
        t = json.loads(rf.read_text())
        diff = lambda r: f"{r['fixed_mrr@25']:.3f} → {r['share_mrr@25']:.3f} ({r['difference']:+.3f} [{r['interval_95'][0]:+.3f}, {r['interval_95'][1]:+.3f}])"  # noqa: E731
        setnames = {"tier1_test_like": "**legacy tier 1, test-like**: the 188 molecules of Enveda natural products and TIMS Bench plant standards",
                    "tier1_gnps_in_a_database": "legacy tier 1, timsTOF GNPS uploads that a database lists", "tier1_gnps_A": "… of those, in COCONUT or a biological source",
                    "tier1_gnps_B": "… of those, in PubChem only", "tier1_all": "**legacy tier 1, all** (with 1,010 GNPS uploads in no database, misses by definition)",
                    "tier2_all": "**legacy tier 2, all**: public-library molecules, other instruments"}
        w = t["weights"]
        L += ["## The refit test: should the cut by share be the default?", "",
              "The ranking stage's weights were fitted on lists cut at 20. Here they are fitted again on the cut by share's lists, by the same procedure (`pipeline/isomer_rank/fit.py`:",
              "the same sets, weighting, penalty and five folds). **That procedure fits and reads on the legacy dev tiers, not on the evaluation datasets**, so this table is on",
              "them (`pipeline/isomer_rank/recall.py`: each molecule with weights fitted without its fold); the evaluation datasets follow in the next section. Each reading is set",
              "against the committed reading of the fixed cut, paired by molecule ([`refit_share.json`](refit_share.json), `scripts/refit_on_share.py`; the fits and readings",
              "themselves are in [`refit_share/`](refit_share/)). No molecule of the legacy tiers was seen by the archived ranker. \"Tier 0\" and \"tier 1\" in the column heads are the",
              "ranking stage's two tiers: without and with the ranker.", "",
              "| weights fitted on | tier 0: a | λ | tier 1: a | λ | b | molecules of the fit |", "|---|---:|---:|---:|---:|---:|---:|"]
        for lab, key in (("the fixed cut's lists (shipped)", "fixed"), ("the cut by share's lists", "share")):
            w0, w1 = w["tier_0"][key], w.get("tier_1", {}).get(key)
            L.append(f"| {lab} | {w0['a']:.3f} | {w0['lambda']:.4f} | " + (f"{w1['a']:.3f} | {w1['lambda']:.4f} | {w1['b']:.2f}" if w1 else " | | ") + f" | {w['tier_0']['molecules'][key]:,} |")
        L += ["", "The fit has more molecules because more answers are among the candidates. Under tier 1 the formula's weight rises by half: deeper lists hold formulas with",
              "low scores, and the fit leans on the score to keep them down.", "",
              "MRR@25, the fixed cut with its weights → the cut by share with its weights (the difference, paired, with its 95 % interval):", "",
              "| set | molecules | answer among the candidates | tier 0: library off | no public spectrum | with public spectra | tier 1: library off | no public spectrum | with public spectra |",
              "|---|---:|---|---|---|---|---|---|---|"]
        for name, e in t["sets"].items():
            r, ac = e["readings"], e["answer_among_candidates"]
            L.append(f"| {setnames.get(name, name)} | {e['molecules']:,} | {pct(ac['fixed'])} → {pct(ac['share'])} | " + " | ".join(
                diff(r[k]) if k in r else "" for k in ("nolib", "hide_answer", "hide_queries", "t1_nolib", "t1_hide_answer", "t1_hide_queries")) + " |")
        L += ["", "Every molecule of a set counts in every column (a molecule left without a reference spectrum under \"with public spectra\" is read by its score), so the last",
              "column of each tier is lower than the recall page's, which reads only the molecules that still have a reference.", ""]
        if rx.exists():
            x = json.loads(rx.read_text())
            L += ["**The decision reading** on the external check, made once, after the rule below was written "
                  "([`refit_share_external.json`](refit_share_external.json)). The cut by share with the weights fitted on its lists, against the evaluation run's own",
                  "outputs (the fixed cut, the shipped weights). \"Twins hidden\" is the board-like condition of [the evaluation page](../evaluation/pipeline_readings.md).", "",
                  "| dataset | molecules | candidates per molecule (mean) | tier 0: library off | twins hidden | tier 1: library off | twins hidden |", "|---|---:|---|---|---|---|---|"]
            for ds, e in x["datasets"].items():
                for tag, lab in (("all", ""), ("never_seen_by_the_ranker", ", the molecules the ranker never saw")):
                    r = e["readings"]
                    L.append(f"| {names[ds]}{lab} | {r['t0_nolib'][tag]['molecules']:,} | " + (f"{num(e['candidates_mean']['fixed'])} → {num(e['candidates_mean']['share'])}" if tag == "all" else "") + " | "
                             + " | ".join(diff(r[k][tag]) for k in ("t0_nolib", "t0_twins", "t1_nolib", "t1_twins")) + " |")
            L += ["", f"> {x['rule']}", "",
                  "- **By the rule the cut by share qualifies**: no dev reading is lower with an interval below zero, and on CASMI 2022 with the twins hidden tier 0 is higher",
                  "  and tier 1 is not lower.",
                  "- **Where the gain is.** On the dev tiers, whose fixed cut loses 8 to 14 % of the answers, it is +0.02 to +0.05 under tier 1. On CASMI 2022 the fixed cut",
                  "  already hands on the answer's formula for 95.9 %, and the gain there comes from the molecules that have reference spectra or that the ranker was trained on.",
                  "  On the 396 it never saw the reading is flat under tier 0 and 0.006 lower under tier 1, inside its interval. The cut hands on a seventh fewer candidates there.",
                  "- **What the test does not separate**: the cut from the refitted weights. The comparison is the one a switch of the default would make, both together.", ""]
    fo = RESULTS / "refit_share_folds.json"
    if fo.exists() and rx.exists():
        f_, x_ = json.loads(fo.read_text()), json.loads(rx.read_text())
        diff = lambda r: f"{r['fixed_mrr@25']:.3f} → {r['share_mrr@25']:.3f} ({r['difference']:+.3f} [{r['interval_95'][0]:+.3f}, {r['interval_95'][1]:+.3f}])"  # noqa: E731
        order = ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress", "casmi2022_transfer", "casmi2017"]
        both = {**f_["datasets"], **x_["datasets"]}
        L += ["## The change of the default on the evaluation datasets", "",
              "Since 12 November 2026 the cut by share is the isomer stage's default and the weights fitted on its lists are the ranking stage's. This is that change read on the six",
              "evaluation datasets: the pipeline before it (the fixed cut of 20 with its weights: the evaluation run's own outputs) → the pipeline after it. MRR@25 over every",
              "molecule read, the difference paired by molecule with its 95 % interval ([`refit_share_folds.json`](refit_share_folds.json) for the four datasets with folds, their",
              "molecules of folds 0 to 4; [`refit_share_external.json`](refit_share_external.json) for the two CASMI datasets, the external check, read once).", "",
              "- **Library off**: the score alone. **Twins hidden**: the library rule on, the query's own library copies hidden, and a molecule whose structure only the spectral",
              "  libraries hold counted as a miss: the board-like condition of [the evaluation page](../evaluation/pipeline_readings.md).",
              "- **Tier 0** is the ranking stage without the ranker (its default); **tier 1** adds the archived ranker's cosine.",
              "- **The molecules the ranker never saw** are the rows to read for tier 1 on Public natural products and GNPS timsTOF stress: the ranker was trained on most of the others.", "",
              "| dataset | molecules | answer among the candidates | candidates per molecule (mean) | tier 0: library off | tier 0: twins hidden | tier 1: library off | tier 1: twins hidden |",
              "|---|---:|---|---|---|---|---|---|"]
        for ds in order:
            if ds not in both:
                continue
            e = both[ds]
            r = e["readings"]
            ac = e.get("answer_among_candidates")
            for tag, lab in (("all", ""), ("never_seen_by_the_ranker", ", the molecules the ranker never saw")):
                if tag not in r["t0_nolib"] or (tag != "all" and r["t0_nolib"][tag]["molecules"] == r["t0_nolib"]["all"]["molecules"]):
                    continue
                cells = [diff(r[k][tag]) if k in r and tag in r[k] else "not run" for k in ("t0_nolib", "t0_twins", "t1_nolib", "t1_twins")]
                L.append(f"| {names[ds]}{lab} | {r['t0_nolib'][tag]['molecules']:,} | " + (f"{pct(ac['fixed'])} → {pct(ac['share'])}" if ac and tag == "all" else "") + " | "
                         + (f"{num(e['candidates_mean']['fixed'])} → {num(e['candidates_mean']['share'])}" if tag == "all" else "") + " | " + " | ".join(cells) + " |")
        L += ["", "For the two CASMI datasets the answer's formula is handed on for 95.9 → 98.3 % (CASMI 2022 transfer) and 97.6 → 99.4 % (CASMI 2017): \"The external check\", above.",
              "No dataset reads lower with an interval below zero. The gain is largest where the fixed cut lost the most answers, on GNPS timsTOF stress and Public natural",
              "products. On Enveda natural products and TIMS Bench plant standards tier 0 is the same within a molecule, with a sixth fewer candidates, and tier 1 gains",
              "0.02 with the library off: the formula's weight is higher in the weights fitted on the new lists. On CASMI 2022 transfer the gain is on the molecules with",
              "reference spectra or in the ranker's training set; its 396 molecules the ranker never saw read the same under tier 0 and 0.006 lower under tier 1, inside the interval.",
              "Tier 1 on GNPS timsTOF stress was not run for this table; [the evaluation page](../evaluation/pipeline_readings.md), the current pipeline's standing reading on the",
              "six datasets, has it.", ""]
    L += ["## Reproduce", "", "```sh",
          ".venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py fit      # folds 0-4",
          ".venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py check    # the external check: once per finished candidate",
          ".venv/bin/python -I pipeline/results/formula_to_isomer/scripts/cut_through_ranking.py    # the cut by share through the ranking stage (tier 1: about 15 minutes without GNPS)",
          ".venv/bin/python -I pipeline/results/formula_to_isomer/scripts/refit_on_share.py prepare|tier0|caches|tier1|compare|external --source <the fixed cut's build tree>",
          "                                                                                         # the refit test: in a checkout of its own (the script's docstring)",
          ".venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py render", "```", "",
          "It needs the evaluation build (`build/evaluation/`), the evaluation runs (`build/evaluation_runs/`) and the index; `--evaluation`, `--runs` and `--index` name them elsewhere."]
    (RESULTS / "posterior_cut.md").write_text("\n".join(L) + "\n")
    print(f"wrote {RESULTS / 'posterior_cut.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["fit", "check", "render"])
    ap.add_argument("--runs", default=str(ROOT / "build" / "evaluation_runs"), help="the evaluation runs (default %(default)s)")
    ap.add_argument("--evaluation", default=str(EVALUATION), help="the evaluation build's root (default %(default)s)")
    ap.add_argument("--index", default=str(INDEX_DIR), help="the index directory (default %(default)s)")
    ap.add_argument("--view", default=VIEW)
    ap.add_argument("--again", action="store_true", help="check: read the external check although its record exists")
    a = ap.parse_args()
    {"fit": fit, "check": check, "render": render}[a.command](a)


if __name__ == "__main__":
    main()
