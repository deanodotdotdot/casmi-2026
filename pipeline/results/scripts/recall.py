"""The pipeline's recall on the legacy dev tiers, end to end through the stages built so far: is the answer's formula
among the formulas the enumerator writes for the molecule (pipeline/formula/recall.py's reading), and does the formula
scorer (pipeline/formula_rank) rank it within the first k, is the answer among the known isomers the isomer stage
(pipeline/formula_to_isomer) hands on, and where does the ranking stage (pipeline/isomer_rank) place it? Writes
pipeline/results/recall.json and pipeline/results/README.md from the stages' committed records, so that every number
on the page is the records'.

The legacy dev tiers are a second reading. A change to the pipeline is tested on the evaluation datasets
(pipeline/results/evaluation/README.md), under their names; this page is re-run when a stage's legacy records move.

  .venv/bin/python -I pipeline/results/scripts/recall.py                          # re-read the records, rewrite the page
  .venv/bin/python -I pipeline/results/scripts/recall.py --log "what changed"     # and add the reading to the history

Reads pipeline/results/formula/recall_t{1,2}.csv and stage_t{1,2}.json (the enumerator: found or not, the slice, the
mass, the table's size, the configuration), pipeline/results/formula_rank/<run>_t{1,2}.csv and .json (the scorer's
per-molecule ranks and its run record; --run, default scorer_rank_peaks, the scorer's defaults), and, for tier 2's
library labels, molecule_id and query_lib of build/benchmark/tier2_answers.parquet. The isomer stage's rows are copied
from pipeline/results/formula_to_isomer/recall_share_t{1,2}.json and recall_top<N>_t{1,2}.json
(pipeline/formula_to_isomer/recall.py's reading) for each cut of CUTS whose two records exist; the first, the stage's
default cut, is the headline. The ranking stage's rows are copied from
pipeline/results/isomer_rank/recall_t{1,2}.json (pipeline/isomer_rank/recall.py's reading: hit@1, hit@5, hit@25 and
MRR@25 with the library off, with no public spectrum and with public spectra) when both exist: tier 0's, and tier 1's
beside it when its runs are there; the history logs the tier the stage runs by default (pipeline/isomer_rank/weights.py,
TIER).
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "pipeline" / "results"
STAGE = RESULTS / "formula"
RANK = RESULTS / "formula_rank"
ISOMERS = RESULTS / "formula_to_isomer"
RANKING = RESULTS / "isomer_rank"
RANKING_READINGS = {"nolib": "library off", "hide_answer": "no public spectrum", "hide_queries": "with public spectra"}
HEADLINE_SETS = {"tier 1, test-like": "tier1_test_like", "tier 1, all": "tier1_all", "tier 2, all": "tier2_all"}
CUTS = ("share", 20, 50, 100)  # the isomer stage's cuts read: the default first (the cut by share, since 12 November 2026), then the fixed cuts


def cut_record(cut, tier: int) -> Path:
    return ISOMERS / (f"recall_share_t{tier}.json" if cut == "share" else f"recall_top{cut}_t{tier}.json")


def cut_label(cut) -> str:
    return "by share" if cut == "share" else f"top {cut}"
ISOMER_SETS = {"tier1_test_like": "**tier 1, test-like**", "tier1_gnps_in_a_database": "tier 1, GNPS uploads in a database",
               "tier1_gnps_in_no_database": "tier 1, GNPS uploads in no database", "tier1_all": "**tier 1, all**", "tier2_all": "**tier 2, all**"}
KS = (1, 3, 5, 10, 20, 50, 100)
BANDS = [157, 300, 500, 700, 900, 1200]  # scorer_rank.py's mass bands
BAND_LABELS = [f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])]
MIN_LIBRARY = 50  # tier 2 libraries with fewer molecules are pooled into one row
HEADLINE = ("tier 1, test-like", "tier 1, all", "tier 2, all")


def short(commit: str) -> str:
    h, _, rest = commit.partition("-")
    return h[:7] + (f"-{rest}" if rest else "")


def pair(c1: str, c2: str) -> str:
    """Two tiers' commits, written once when they agree."""
    return c1 if c1 == c2 else f"{c1} (tier 1), {c2} (tier 2)"


def molecules(tier: int, run: str) -> pd.DataFrame:
    """One row per molecule of the tier: found (the answer's formula enumerated), rank and mass_rank (the answer's
    pessimistic rank by llr and by the distance from the consensus mass; NaN when not found or not scorable)."""
    d = pd.read_csv(STAGE / f"recall_t{tier}.csv").set_index("molecule_id")
    rk = pd.read_csv(RANK / f"{run}_t{tier}.csv", usecols=["molecule_id", "llr_rank_pess", "abs_ppm_rank_pess"]).set_index("molecule_id")
    absent = d.index[d.found & ~d.index.isin(rk.index)]
    if len(absent):
        sys.exit(f"tier {tier}: {len(absent)} molecules whose answer was enumerated are missing from {run}_t{tier}.csv; re-run the scorer")
    d = d.join(rk)
    d["rank"] = d.llr_rank_pess.where(d.found)
    d["mass_rank"] = d.abs_ppm_rank_pess.where(d.found)
    d["unscorable"] = d.found & d.llr_rank_pess.isna()
    d["band"] = pd.cut(d.exact_mass, BANDS, right=False, labels=BAND_LABELS).astype(str)
    if tier == 2:
        lib = pq.read_table(ROOT / "build" / "benchmark" / "tier2_answers.parquet", columns=["molecule_id", "query_lib"]).to_pandas()
        d["library"] = d.index.map(lib.set_index("molecule_id").query_lib)
    return d


def block(g: pd.DataFrame) -> dict:
    r = np.nan_to_num(g["rank"].to_numpy(float), nan=np.inf)
    m = np.nan_to_num(g["mass_rank"].to_numpy(float), nan=np.inf)
    return {"molecules": int(len(g)), "formulas_per_molecule_median": float(g.n_formulas.median()),
            "enumerated": float(g.found.mean()), "unscorable": int(g.unscorable.sum()),
            "recall_at_k": {str(k): float((r <= k).mean()) for k in KS},
            "mass_alone_at_k": {str(k): float((m <= k).mean()) for k in KS}}


def inputs(run: str) -> dict:
    out = {"scorer_run": run}
    for t in (1, 2):
        s = json.loads((STAGE / f"stage_t{t}.json").read_text())
        k = json.loads((RANK / f"{run}_t{t}.json").read_text())["record"]
        p = k.get("scorer_parameters", {})
        out[f"tier{t}"] = {"stage_commit": short(s["git_commit"]), "ppm": s["config"]["ppm"], "elements": s["config"]["elements"],
                           "precision_term": s["config"]["precision_term"], "molecules_excluded": s["counts"].get("molecules_excluded", 0),
                           "scorer_commit": short(k["git_commit"]), "scorer_version": p.get("version"), "pi": p.get("PI"),
                           "chance_window": p.get("CHANCE_WINDOW"), "prior": p.get("PRIOR", 0.0), "cap": k["cap"],
                           "sampled_molecules": k["sampled_molecules"]}
    return out


def isomers() -> dict | None:
    """The isomer stage's reading by set at each cut of CUTS with both records; None until the headline cut has them."""
    keep = ("molecules", "formula_in_top", "answer_among_candidates", "candidates_per_molecule")
    cuts = {}
    for n in CUTS:
        paths = [cut_record(n, t) for t in (1, 2)]
        if not all(p.exists() for p in paths):
            continue
        recs = [json.loads(p.read_text()) for p in paths]
        sr = [r["stage_record"] for r in recs]
        cuts[str(n)] = {"sets": {name: {k: g[k] for k in keep} | {"formula_in_top_answer_not_found": len(g["formula_in_top_answer_not_found"])}
                                 for r in recs for name, g in r["sets"].items()},
                        "stage_commit": pair(short(sr[0]["git_commit"]), short(sr[1]["git_commit"])),
                        "scores": [r["input"]["scores"] for r in sr], "restricted": all(r["input"]["scores_restricted"] for r in sr)}
    if str(CUTS[0]) not in cuts:
        return None
    sr = json.loads(cut_record(CUTS[0], 1).read_text())["stage_record"]
    return {"cuts": cuts, "top": CUTS[0], "min_share": sr["config"].get("min_share"), "most": sr["config"]["top"], "index_commit": short(sr["index"]["git_commit"]),
            "index_rows": sr["index"]["rows"], "index_formulas": sr["index"]["formulas"]}


def isomer_section(iso: dict | None) -> tuple[str, str]:
    """The page's isomer-stage tables and its line under "The records behind it"; empty before the stage has records."""
    if iso is None:
        return "", ""
    top, head = iso["top"], iso["cuts"][str(iso["top"])]
    rows = "\n".join(
        f"| {ISOMER_SETS.get(n, n)} | {g['molecules']:,} | {pct(g['formula_in_top'] / g['molecules'])} | {pct(g['answer_among_candidates'] / g['molecules'])} | "
        f"{g['formula_in_top_answer_not_found']} | {g['candidates_per_molecule']['median']:,.0f} | {g['candidates_per_molecule']['p90']:,.0f} |"
        for n, g in head["sets"].items())
    cuts = list(iso["cuts"])
    by_cut = "\n".join(
        f"| {ISOMER_SETS.get(n, n)} | " + " | ".join(pct(iso["cuts"][c]["sets"][n]["answer_among_candidates"] / iso["cuts"][c]["sets"][n]["molecules"]) for c in cuts)
        + " | " + " | ".join(f"{iso['cuts'][c]['sets'][n]['candidates_per_molecule']['median']:,.0f} / {iso['cuts'][c]['sets'][n]['candidates_per_molecule']['p90']:,.0f}"
                             for c in cuts) + " |"
        for n in head["sets"])
    share = top == "share"
    what = (f"hands on a molecule's formulas *that have a known structure*, in the scorer's order, while one structure of the formula keeps a posterior of at least "
            f"{iso['min_share']:g} (the cut by share: the first such formula always, at most {iso['most']}), and every known structure filed under them, unranked"
            if share else f"takes each molecule's first {top} formulas *that have a known structure*, in the scorer's order, and hands on every known structure filed under "
                          f"them, unranked")
    handed = "handed on" if share else f"in the {top}"
    counted = ("- **Only formulas with a known structure are walked**: a formula under which the index files nothing is passed over. The scorer scores every such formula\n"
               "  of every table, so no rank here is estimated from a sample.\n"
               "- **The cut by share** gives few formulas where the scorer is decisive and many where its scores are flat; its posterior, its threshold and its reading on\n"
               "  the evaluation datasets: [formula_to_isomer/posterior_cut.md](formula_to_isomer/posterior_cut.md)." if share else
               f"- **The {top} are counted among the formulas with a known structure**: a formula under which the index files nothing is\n"
               f"  passed over and does not count. The scorer scores every such formula of every table, so no rank here is estimated\n"
               f"  from a sample. That is why the formula is in the {top} more often here than at @{top} in the table above, which\n"
               f"  counts every formula and scales a large table's ranks from a sample.")
    table = f"""
### Through the isomer stage

The [isomer stage](../formula_to_isomer/README.md) {what}.

| set | molecules | answer's formula {handed} | answer among the candidates | formula {handed}, answer not found | candidates per molecule (median) | (p90) |
|---|---:|---:|---:|---:|---:|---:|
{rows}

- **Answer among the candidates**: a candidate's competition key equals the answer's, exactly. The denominator is every
  molecule in the set.
{counted}
- **In no database**: every dev molecule is in the list of known structures through the library that measured it, so
  this row is not what a molecule in no database gets. On the hidden test such a molecule is a miss by construction.

The same at each cut the stage was run with (`--cut share`, the default; `--cut top --top N`, the fixed cuts):

| set | answer among the candidates: """ + " | ".join(cut_label(c) for c in iso["cuts"]) + " | candidates per molecule (median / p90): " + " | ".join(cut_label(c) for c in iso["cuts"]) + """ |
|---|""" + "---:|" * (2 * len(cuts)) + f"""
{by_cut}
"""
    names = ", ".join(f"`recall_{'share' if c == 'share' else 'top' + c}_t{{1,2}}.json`" for c in cuts)
    line = (f"\n- **Isomer stage**: in `formula_to_isomer/`, {names} ([the stage](formula_to_isomer/README.md)) and their "
            f"per-molecule `.csv` (commit {head['stage_commit']}; the index of {iso['index_rows']:,} known structures under {iso['index_formulas']:,} "
            f"formulas, built at {iso['index_commit']}; scores `{'`, `'.join(head['scores'])}`, "
            f"{'restricted to the formulas with a known structure' if head['restricted'] else 'every formula'}).")
    return table, line


def default_tier() -> int:
    """The tier the ranking stage runs by default (pipeline/isomer_rank/weights.py, TIER)."""
    m = re.search(r"^TIER = (\d)", (ROOT / "pipeline" / "isomer_rank" / "weights.py").read_text(), re.M)
    return int(m.group(1)) if m else 0


def ranking() -> dict | None:
    """The ranking stage's reading by set (pipeline/results/isomer_rank/recall_t{1,2}.json); None until both exist.
    Tier 1's readings (`readings_t1`, with their paired difference from tier 0) when its runs are in both records."""
    paths = [RANKING / f"recall_t{t}.json" for t in (1, 2)]
    if not all(p.exists() for p in paths):
        return None
    recs = [json.loads(p.read_text()) for p in paths]
    keep = ("molecules", "hit@1", "hit@5", "hit@25", "mrr@25", "intervals")
    tier1 = all(f"t1_{r}" in rec["runs"] for rec in recs for r in RANKING_READINGS)
    sets = {name: {"molecules": g["molecules"], "answer_among_candidates": g["answer_among_candidates"],
                   "readings": {r: {k: g["readings"][r][k] for k in keep} for r in RANKING_READINGS if r in g["readings"]},
                   **({"readings_t1": {r: {**{k: g["readings"][f"t1_{r}"][k] for k in keep}, "minus_tier0": g["readings"][f"t1_{r}"].get("minus_tier0")}
                                       for r in RANKING_READINGS}} if tier1 else {})}
            for rec in recs for name, g in rec["sets"].items()}
    run = recs[0]["runs"]["hide_answer"]
    fit = json.loads((RANKING / "fit.json").read_text())
    out = {"sets": sets, "stage_commit": pair(short(recs[0]["runs"]["nolib"]["git_commit"]), short(recs[1]["runs"]["nolib"]["git_commit"])),
           "q": run["q"], "cutoff": run["cutoff"], "keep": run["keep"], "weights": {"a": fit["shipped"]["a"], "lambda": fit["shipped"]["lambda"]},
           "reference": run["reference"], "default_tier": default_tier(), "tier1": tier1}
    if tier1 and (RANKING / "fit_tier1.json").exists():
        f1 = json.loads((RANKING / "fit_tier1.json").read_text())["shipped"]
        out["weights_t1"] = {"a": f1["a"], "lambda": f1["lambda"], "b": f1["b"]}
        out["stage_commit_t1"] = pair(short(recs[0]["runs"]["t1_nolib"]["git_commit"]), short(recs[1]["runs"]["t1_nolib"]["git_commit"]))
    return out


def ranking_section(rk: dict | None) -> tuple[str, str]:
    """The page's ranking-stage table and its line under "The records behind it"; empty before the stage has records."""
    if rk is None:
        return "", ""

    def cells(r: dict) -> str:
        i = r["intervals"]["mrr@25"]
        return " | ".join(pct(r[f"hit@{k}"]) for k in (1, 5, 25)) + f" | {r['mrr@25']:.3f} [{i[0]:.3f}, {i[1]:.3f}]"
    rows = "\n".join(
        f"| {ISOMER_SETS.get(n, n)} | {g['molecules']:,} | {cells(g['readings']['nolib'])} | {cells(g['readings']['hide_answer'])} | "
        f"{g['readings']['hide_queries']['molecules']:,} | {cells(g['readings']['hide_queries'])} |"
        for n, g in rk["sets"].items() if n in ISOMER_SETS)
    table = f"""
### Through the ranking stage

The [ranking stage](../isomer_rank/README.md), tier 0, scores every candidate by its class prior (q = {rk['q']:.3f} to the
PubChem-only class), its literature counts and its formula's score, sorts each molecule's candidates once with its library
hits (mean cosine {rk['cutoff']}) first, and the submission takes the first 25. Read three ways: with the library off; with
**no public spectrum** (every reference spectrum of the answer's key hidden); and **with public spectra** (only the
query spectra and their twins hidden), over the molecules that still have a reference spectrum of the answer.

| set | molecules | library off: hit@1 | hit@5 | hit@25 | MRR@25 | no public spectrum: hit@1 | hit@5 | hit@25 | MRR@25 | with public spectra: molecules read | hit@1 | hit@5 | hit@25 | MRR@25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{rows}

- **Denominators**: every molecule of the set; an answer not among the candidates, or ranked below 100, is a miss. The
  GNPS uploads in no database are misses by definition, in their row and in tier 1's total. MRR@25 with its 95 %
  bootstrap interval.
- **Weights**: a = {rk['weights']['a']} and λ = {rk['weights']['lambda']}, fitted on tier 2 and the GNPS uploads in a
  database; those two sets are read with weights cross-fitted without their fold, the test-like slice with the shipped
  ones. By PubMed stratum, re-weighted, by ion mode and at other q: [isomer_rank/recall.md](isomer_rank/recall.md).
"""
    if rk.get("tier1"):
        def t1cells(r: dict) -> str:
            i, d = r["intervals"]["mrr@25"], r.get("minus_tier0") or {}
            return (" | ".join(pct(r[f"hit@{k}"]) for k in (1, 25)) + f" | {r['mrr@25']:.3f} [{i[0]:.3f}, {i[1]:.3f}]"
                    + (f" | {d['delta']:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}]" if d else " | –"))
        rows1 = "\n".join(
            f"| {ISOMER_SETS.get(n, n)} | {g['molecules']:,} | {t1cells(g['readings_t1']['nolib'])} | {t1cells(g['readings_t1']['hide_answer'])} | "
            f"{g['readings_t1']['hide_queries']['molecules']:,} | {t1cells(g['readings_t1']['hide_queries'])} |"
            for n, g in rk["sets"].items() if n in ISOMER_SETS)
        w1 = rk.get("weights_t1", {})
        table += f"""
**Tier 1** adds b times the archived contrastive ranker's cosine (a = {w1.get('a')}, λ = {w1.get('lambda')}, b = {w1.get('b')}; the same
sets, readings and cross-fitting); the last column of each reading is tier 1 minus tier 0, paired by molecule. The stage
runs tier {rk['default_tier']} by default. All of tier 1's readings, its bars and its blind control:
[isomer_rank/tier1.md](isomer_rank/tier1.md).

| set | molecules | library off: hit@1 | hit@25 | MRR@25 | minus tier 0 | no public spectrum: hit@1 | hit@25 | MRR@25 | minus tier 0 | with public spectra: molecules read | hit@1 | hit@25 | MRR@25 | minus tier 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{rows1}
"""
    line = (f"\n- **Ranking stage**: [`isomer_rank/recall_t1.json`, `_t2.json`](isomer_rank/README.md) and their per-molecule `.csv` "
            f"(commit {rk['stage_commit']}; the reference file of {rk['reference']['spectra']:,} spectra under {rk['reference']['keys']:,} keys, "
            f"built at {short(rk['reference']['git_commit'])}; the weights in `isomer_rank/fit.json`).")
    return table, line


def reading(run: str) -> dict:
    t1, t2 = molecules(1, run), molecules(2, run)
    sets = {"tier 1, test-like": block(t1[t1.slice.isin(["np", "tb"])]), "tier 1, GNPS uploads": block(t1[t1.slice == "gnps"]),
            "tier 1, all": block(t1), "tier 2, all": block(t2)}
    sizes = t2.library.value_counts()
    big = [lib for lib, n in sizes.items() if n >= MIN_LIBRARY]
    libs = {lib: block(t2[t2.library == lib]) for lib in big}
    small = t2[~t2.library.isin(big)]
    libs[f"{t2.library[~t2.library.isin(big)].nunique()} smaller libraries"] = block(small)
    bands = {f"tier {t}": {b: block(d[d.band == b]) for b in BAND_LABELS if (d.band == b).any()} for t, d in ((1, t1), (2, t2))}
    return {"inputs": inputs(run), "sets": sets, "tier2_by_library": libs, "by_band": bands, "isomers": isomers(), "ranking": ranking()}


def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def row(name: str, b: dict) -> str:
    return (f"| {name} | {b['molecules']:,} | {b['formulas_per_molecule_median']:,.0f} | {pct(b['enumerated'])} | "
            + " | ".join(pct(b["recall_at_k"][str(k)]) for k in KS) + f" | {pct(b['mass_alone_at_k']['10'])} |")


HEAD = ("| {first} | molecules | formulas per molecule (median) | answer's formula enumerated | "
        + " | ".join(f"@{k}" for k in KS) + " | mass alone @10 |\n|---|" + "---:|" * (4 + len(KS)))


def module_version() -> str | None:
    m = re.search(r'^VERSION = "([^"]+)"', (ROOT / "pipeline" / "formula_rank" / "score.py").read_text(), re.M)
    return m.group(1) if m else None


def render(rec: dict) -> str:
    cur, hist = rec["current"], rec["history"]
    i1, i2 = cur["inputs"]["tier1"], cur["inputs"]["tier2"]
    s = cur["sets"]
    sets = "\n".join(row(f"**{n}**" if n in HEADLINE else n, b) for n, b in s.items())
    libs = "\n".join(row(n, b) for n, b in cur["tier2_by_library"].items())
    band_rows = []
    for b in BAND_LABELS:
        cells = []
        for t in ("tier 1", "tier 2"):
            x = cur["by_band"][t].get(b)
            cells += ([f"{x['molecules']:,}", pct(x["enumerated"]), pct(x["recall_at_k"]["1"]), pct(x["recall_at_k"]["10"]), pct(x["recall_at_k"]["100"])]
                      if x else ["0", "", "", "", ""])
        band_rows.append(f"| {b} | " + " | ".join(cells) + " |")
    history = "\n".join(
        f"| {h['date']} | {h['note']} | " + " | ".join(f"{pct(h['headline'][n]['1'])} / {pct(h['headline'][n]['10'])}" for n in HEADLINE)
        + " | " + (" · ".join(f"{h['ranking'][n]['hide_answer']:.3f} / {h['ranking'][n]['hide_queries']:.3f}" for n in HEADLINE) if h.get("ranking") else "")
        + f" | stage {h['inputs']['stage']}, scorer {h['inputs']['scorer']}" + (f", ranking {h['inputs']['ranking']}" if h["inputs"].get("ranking") else "")
        + " |" for h in hist) or "| | (no reading logged yet) | | | | | |"
    mv = module_version()
    versions = {i1["scorer_version"], i2["scorer_version"]}
    stale = "" if versions == {mv} else (
        f" The scorer records were made by revision {' and '.join(sorted(v or '?' for v in versions))} of `score.py`; the module "
        f"is now revision {mv} (its `VERSION` note says what changed), so re-score both tiers to bring this reading up to date.")
    window = "the Dalton chance density" if i1["chance_window"] is None else f"a ±{i1['chance_window']}-tolerance chance window"
    precision = ", widened by the precursor label's precision" if i1["precision_term"] else ""
    isomer_table, isomer_line = isomer_section(cur.get("isomers"))
    ranking_table, ranking_line = ranking_section(cur.get("ranking"))
    return f"""# The pipeline's recall on the legacy dev tiers

**These are the legacy dev tiers, kept as a second reading.** A change to the pipeline is tested on the
[evaluation datasets](evaluation/README.md), under their own names: Enveda natural products, TIMS Bench plant
standards, Public natural products, GNPS timsTOF stress, CASMI 2022 transfer and CASMI 2017
([the pipeline's reading on them](evaluation/pipeline_readings.md)). The names on this page are older:

- **tier 1, test-like**: the 188 molecules of the Enveda natural products and TIMS Bench plant standards datasets.
- **tier 1, GNPS uploads**: timsTOF spectra uploaded to GNPS, the source of GNPS timsTOF stress.
- **tier 2**: 3,172 molecules of the public libraries, measured on other instruments; it overlaps Public natural
  products.

How far the answer gets through the stages built so far: is its molecular formula among the formulas the
[enumerator](../formula/README.md) writes for the molecule, does the [formula scorer](../formula_rank/README.md)
rank it within the first k, is the answer among the known isomers the [isomer stage](../formula_to_isomer/README.md)
hands on, and where does the [ranking stage](../isomer_rank/README.md) place it? This page is written by
`scripts/recall.py` from the stages' committed records, so every
figure is the records'. When a change moves a stage's legacy records, re-run the script, with `--log "what changed"` to
add the reading to the history below.

## Where it stands

{HEAD.format(first="set")}
{sets}

- **Recall at k**: the share of the set's molecules whose answer's formula is enumerated and ranked within the first k
  by the scorer's `llr`, ties counted against the answer. The denominator is every molecule in the set: a molecule
  whose answer is not enumerated counts as a miss, and so does one with no spectrum the scorer can use
  ({s['tier 1, all']['unscorable']} in tier 1, {s['tier 2, all']['unscorable']} in tier 2).
- **Mass alone**: the same reading with the formulas ordered by their distance from the consensus mass, the baseline
  the scorer has to beat.
- **Large tables**: a molecule with more than {i1['cap']:,} formulas is scored on its answer and a uniform sample of
  {i1['cap']:,}, and its rank is the sample's scaled to the table ({i1['sampled_molecules']} molecules in tier 1,
  {i2['sampled_molecules']} in tier 2).
- **The sets**: tier 1 is read without its final held-out slice ({i1['molecules_excluded']} molecules,
  `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`). Its test-like slice, the Enveda NP examples and the
  TIMS-Bench spike-ins (`np`, `tb`), is the closest to the hidden test and the reading to trust; its GNPS uploads are
  foreign libraries, some of whose precursors are recorded 10–20 ppm off (the enumerator's misses). Tier 2 is the public libraries; some of them compute
  the precursor from the structure (multims2), where mass alone is unbeatable by construction.
{isomer_table}{ranking_table}
### Tier 2 by library

{HEAD.format(first="library")}
{libs}

### By mass band (Da)

| band | tier 1: molecules | enumerated | @1 | @10 | @100 | tier 2: molecules | enumerated | @1 | @10 | @100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(band_rows)}

## History

Logged with `--log`: the headline sets, the formula's recall at 1 / at 10; and, once the ranking stage has records, its
MRR@25 with no public spectrum / with public spectra (tier 1 test-like · tier 1 all · tier 2 all).

| date | what changed | tier 1, test-like | tier 1, all | tier 2, all | ranking: MRR@25 | records |
|---|---|---:|---:|---:|---|---|
{history}

## The records behind it

- **Enumerator**: [`formula/stage_t1.json`, `stage_t2.json`](../formula/README.md) (commit {pair(i1['stage_commit'], i2['stage_commit'])}: ±{i1['ppm']:g} ppm{precision},
  elements {i1['elements']}) and the reading `formula/recall_t1.csv`, `recall_t2.csv`.
- **Scorer**: [`formula_rank/{cur['inputs']['scorer_run']}_t1.csv`, `_t2.csv`](../formula_rank/README.md) and their
  records (commit {pair(i1['scorer_commit'], i2['scorer_commit'])}, `score.py` revision {i1['scorer_version']}: PI
  {i1['pi']}, {window}, prior {i1['prior']}).{stale}{isomer_line}{ranking_line}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="scorer_rank_peaks", help="the scorer run, pipeline/results/formula_rank/<run>_t{1,2}.csv")
    ap.add_argument("--log", metavar="NOTE", help="add this reading to the history, with what changed")
    a = ap.parse_args()
    path = RESULTS / "recall.json"
    rec = json.loads(path.read_text()) if path.exists() else {"history": []}
    rec["current"] = reading(a.run)
    if a.log:
        i = rec["current"]["inputs"]
        entry = {"date": datetime.date.today().isoformat(), "note": a.log,
                 "inputs": {"stage": pair(i["tier1"]["stage_commit"], i["tier2"]["stage_commit"]),
                            "scorer": f"{a.run}, revision {i['tier1']['scorer_version']}, " + pair(i["tier1"]["scorer_commit"], i["tier2"]["scorer_commit"])},
                 "headline": {n: {k: rec["current"]["sets"][n]["recall_at_k"][k] for k in ("1", "10")} for n in HEADLINE}}
        rk = rec["current"].get("ranking")
        if rk is not None:
            t1 = rk.get("default_tier") == 1 and rk.get("tier1")
            if t1:
                w1 = rk["weights_t1"]
                entry["inputs"]["ranking"] = f"tier 1, {rk['stage_commit_t1']}, a {w1['a']}, lambda {w1['lambda']}, b {w1['b']}, q {rk['q']:.3f}"
            else:
                entry["inputs"]["ranking"] = f"{rk['stage_commit']}, a {rk['weights']['a']}, lambda {rk['weights']['lambda']}, q {rk['q']:.3f}"
            entry["ranking"] = {n: {r: rk["sets"][key]["readings_t1" if t1 else "readings"][r]["mrr@25"] for r in RANKING_READINGS} for n, key in HEADLINE_SETS.items()}
        last = rec["history"][-1] if rec["history"] else None
        if last and last["inputs"] == entry["inputs"] and last["headline"] == entry["headline"] and last.get("ranking") == entry.get("ranking"):
            print("the history's last entry already holds this reading; nothing logged")
        else:
            rec["history"].append(entry)
    path.write_text(json.dumps(rec, indent=1) + "\n")
    (RESULTS / "README.md").write_text(render(rec))
    for n in HEADLINE:
        b = rec["current"]["sets"][n]
        print(f"{n:<20} " + "  ".join(f"@{k} {pct(b['recall_at_k'][str(k)])}" for k in KS))


if __name__ == "__main__":
    main()
