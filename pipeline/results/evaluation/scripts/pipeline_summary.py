"""The readings of pipeline_readings.py collated, and the page written from them: per dataset, set against the pipeline
as it was submitted and beside the public board, by whether the ranker was trained on the molecule, by the
answer's documentation and class, and by the number of spectra offered.

  .venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_summary.py [--runs build/evaluation_runs[/branches/<branch>]]

Where it writes depends on the branch checked out (pipeline/paths.py, branch), so that branches never edit the same
files. On main it writes the standard page and its records, below. On any other branch, or a detached head, it writes
pipeline/results/evaluation/readings/<branch>/ (pipeline_readings.md, summary.json, per_molecule.csv): that branch's
reading, committed with the change; after the merge, the integrator writes the standard page again on main and removes
the branch's directory. --runs defaults to pipeline_readings.py's default --out for the same branch
(pipeline/paths.py, runs_dir).

Reads <runs>/<dataset>/<view>/per_molecule.parquet (pipeline_readings.py), the stages' records of every run (which cut
and which weights were read) and the records of the pipeline as submitted (pipeline_readings/submitted_2026-11-11/);
the legacy dev tiers are not read (the evaluation datasets alone are tracked, the user's decision of 12 November 2026). Writes
pipeline/results/evaluation/pipeline_readings/summary.json and per_molecule.csv (one row per case and view: the places
under the nine readings and the strata used here; no structure, no key) and pipeline/results/evaluation/
pipeline_readings.md, the page, so that every figure on it is the records'. Run it again whenever the pipeline changes.

The readings are named by the set of weights (pipeline/isomer_rank/weights.py) and the library condition:
formula_only_*, ranker_glacier_* (the default until 17 November 2026), ranker_fragments_analogues_* and
ranker_glacier_fragments_analogues_* (the default since the user's decisions of 16 to 17 November 2026), each _nolib,
_twins and _noref. A tree written before the fourth set was read has none of its readings, and the page leaves it out. The
records of the pipeline as submitted name theirs by the tiers of that day (place_t0_*, place_t1_*: the sets formula-only
and ranker; pipeline/isomer_rank/README.md, "The sets of weights", holds the mapping), and are read through SUBMITTED_NAMES.

Definitions:
  trained_on   the ranker was trained on the molecule's measured spectra: it is in the cleaned table and not in a
               legacy tier. The rankers' training set was the cleaned table without the 5,806 keys of the legacy tiers,
               for the archived final30 (legacy-pipeline/results/ranker/final30.json) as for sim67, the ranker shipped
               since 12 November 2026, which also trained on simulated spectra of structures that are none of the
               cleaned table's molecules (pipeline/results/simulated_finetune/); for every case of these datasets "in a
               legacy tier" equals membership of that list. The 3,000 validation molecules cannot be told apart here and
               count as trained on.
  reachable    structure_availability is independently_available: the structure is in a database other than the
               spectral libraries. A structure known only through the libraries is in the isomer index because the
               competition's train file is; a hidden-test molecule of that kind would be in no index.
  board-like   the library rule with the query's own library twins hidden, and an unreachable molecule scored 0.
  submitted    the pipeline of 11 November 2026 (the isomer stage's fixed cut of 20 formulas and the weights of that
               day), which made the two submissions the public board scored then. Its records are kept. A board score
               is set beside the readings of the pipeline that was submitted only: the current pipeline's own scores
               (BOARD_CURRENT) beside its readings, an earlier pipeline's beside its kept page (BOARD_PREVIOUS).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import paths as P  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "pipeline_readings"  # the standard page's records
PAGE = OUT.parent / "pipeline_readings.md"  # the standard page
BRANCHES = OUT.parent / "readings"  # a branch's reading: readings/<branch>/
BRANCH = P.branch()
STANDARD = BRANCH == "main"  # only main writes the standard page (a detached head writes readings/detached/)
RUNS = P.runs_dir()  # pipeline_readings.py's default --out
DEFAULT_OUT = OUT if STANDARD else BRANCHES / P.slug(BRANCH or "detached")
DEFAULT_PAGE = PAGE if STANDARD else DEFAULT_OUT / "pipeline_readings.md"
SUBMITTED = OUT / "submitted_2026-11-11"  # the records of the pipeline as submitted (and its page as written then)
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards", "casmi2017": "CASMI 2017",
         "casmi2022_transfer": "CASMI 2022 transfer", "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress"}
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "casmi2017", "casmi2022_transfer", "public_natural_products", "gnps_timstof_stress")
VIEWS = ("up_to_3_spectra", "up_to_1_spectrum", "up_to_8_spectra")
F, G, A, R = "formula_only", "ranker_glacier", "ranker_fragments_analogues", "ranker"  # the readings' sets (pipeline_readings.label); R the submitted pipeline's
D = "ranker_glacier_fragments_analogues"  # the default set since the user's decisions of 16 to 17 November 2026 (the candidate "refit")
SET_NAMES = {F: "formula-only", G: "ranker-glacier", A: "ranker-fragments-analogues", R: "ranker", D: "ranker-glacier-fragments-analogues"}
PREVIOUS_LABEL = {R: "the ranker", A: "the fragment and analogue terms"}  # an earlier pipeline's sets: their weights are not today's
CONFIGS = (f"{F}_nolib", f"{G}_nolib", f"{F}_noref", f"{G}_noref", f"{F}_twins", f"{G}_twins", f"{A}_nolib", f"{A}_noref", f"{A}_twins",
           f"{D}_nolib", f"{D}_noref", f"{D}_twins")
SUBMITTED_NAMES = {"t0": F, "t1": R}  # the submitted records' tier names: tier 0 was the set formula-only, tier 1 the ranker (no GLACIER, then)
BOARD = {F: 0.188, R: 0.264, "hit@25": 0.544, "source": "pipeline/deploy/README.md (submissions 58216323, 58227709); pipeline/results/isomer_rank/shuffle_probe.md"}
# the current pipeline's own scores on the public board, by set of weights (pipeline/deploy/README.md, "Submissions"). The default set, the ranker
# with GLACIER's term, scored 0.392 (sim67 without the term scored 0.348, notebook version 8: the pipeline of 12 November, below); the set with the
# fragment and analogue terms runs without GLACIER's term, on the same ranker.
BOARD_CURRENT: dict = {G: {"public_score": 0.392, "date_utc": "2026-11-13 19:54", "ref": 58319770, "notebook": "mass-spec-pipeline-submit-glacier", "notebook_version": 1,
                           "predicted": 0.387, "range": [0.369, 0.404], "prediction": "pipeline/results/simulated_feature/board_prediction.json",
                           "without_the_term": "sim67 without GLACIER's term scored 0.348 (submission 58269500, notebook mass-spec-pipeline-submit version 8)"},
                       A: {"public_score": 0.386, "date_utc": "2026-11-13 17:23", "ref": 58316440, "notebook": "mass-spec-pipeline-submit", "notebook_version": 12,
                           "predicted": 0.39, "range": [0.37, 0.41], "prediction": "pipeline/results/isomer_rank/board_prediction_tier3_joint.json"},
                       D: {"public_score": 0.409, "date_utc": "2026-11-15 02:57", "ref": 58365931, "notebook": "mass-spec-pipeline-submit-refit", "notebook_version": 1,
                           "predicted": 0.420, "range": [0.405, 0.435], "prediction": "pipeline/results/isomer_rank/combined_set.json"}}
# earlier pipelines that the board scored, each with its own page and records (a board score is set beside those only)
BOARD_PREVIOUS = {"the pipeline of 12 November 2026": {
    "what": "sim67's ranker without GLACIER's term, on the weights the fragment and analogue set still stands on",
    "page": "pipeline_readings/submitted_2026-11-12/pipeline_readings.md", "scores": {R: 0.348}, "notebook_versions": {R: 8}},
    "the pipeline of 13 November 2026 (morning)": {
    "what": "the ranker's λ and b chosen by MRR@25 on the development folds (λ = 0.5, b = 70), and the fragment and analogue weights fitted one on another on those",
    "page": "pipeline_readings/submitted_2026-11-13/pipeline_readings.md", "scores": {R: 0.328, A: 0.371}, "notebook_versions": {R: 10, A: 9}}}
PM = ["0", "1-9", "10-99", "100+"]
CSV_COLUMNS = ["dataset", "view", "n_spectra", "status", "n_candidates", "found", "answer_formula_rank", *[f"place_{c}" for c in CONFIGS], "reachable", "trained_on",
               "structure_availability", "pubchem_only", "max_pmid_count", "pm", "n_target_references_surviving", "absent_train_reference_msg", "in_legacy_tier1",
               "in_legacy_tier2", "fold", "mass_band", "gnps_chemistry_group", "challenge_subgroups"]
BOOT = 2000


def rr(place: pd.Series) -> pd.Series:
    return (1 / place.where(place <= 25)).fillna(0.0)


def submitted_names(d: pd.DataFrame) -> pd.DataFrame:
    """A table of the submitted pipeline's records with its columns under today's names (SUBMITTED_NAMES)."""
    out = {}
    for c in d.columns:
        if c.startswith("place_t"):
            tier, cond = c[len("place_"):].split("_", 1)
            out[c] = f"place_{SUBMITTED_NAMES[tier]}_{cond}"
    return d.rename(columns=out)


DATED_NAMES = {F: "t0", G: "t1", A: "t3"}  # the current table's readings under the names it had from 13 November 2026 until 14 November


def dated_names(d: pd.DataFrame) -> pd.DataFrame:
    """The current per_molecule.csv with its place_ columns under the names it had until 14 November 2026 (place_t0_*,
    place_t1_*, place_t3_*: formula-only, ranker-glacier, ranker-fragments-analogues), for the dated scripts that read it."""
    out = {}
    for c in d.columns:
        for s, t in DATED_NAMES.items():
            if c.startswith(f"place_{s}_") and c[len(f"place_{s}_"):] in ("nolib", "twins", "noref"):
                out[c] = f"place_{t}_{c[len(f'place_{s}_'):]}"
    return d.rename(columns=out)


def scored(d: pd.DataFrame) -> pd.DataFrame:
    """The reciprocal ranks and the board-like columns of a per-molecule table: b_<set> the board-like reciprocal rank,
    hit_<set> the board-like hit@25."""
    for c in d.columns:
        if c.startswith("place_"):
            d[f"rr_{c[len('place_'):]}"] = rr(d[c])
    for s in (F, G, A, R, D):
        if f"place_{s}_twins" in d:
            d[f"b_{s}"] = d[f"rr_{s}_twins"].where(d.reachable, 0.0)
            d[f"hit_{s}"] = ((d[f"place_{s}_twins"] <= 25) & d.reachable).astype(float)
    return d


def load(runs: Path = RUNS) -> pd.DataFrame:
    """Every dataset's and view's per-molecule table. The page reads all six datasets in the three-spectrum view: a
    missing one stops the script (the other views are read where they exist)."""
    missing = [ds for ds in DATASETS if not (runs / ds / VIEWS[0] / "per_molecule.parquet").exists()]
    if missing:
        raise SystemExit(f"{runs} holds no {VIEWS[0]} reading of {', '.join(missing)}: run pipeline_readings.py for them first")
    frames = []
    for view in VIEWS:
        for ds in DATASETS:
            f = runs / ds / view / "per_molecule.parquet"
            if f.exists():
                frames.append(pd.read_parquet(f).assign(view=view))
    d = pd.concat(frames)
    d.index.name = "case_id"
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["pm"] = pd.cut(d.max_pmid_count.fillna(0), [-1, 0, 9, 99, 1e12], labels=PM).astype(str)
    return scored(d)


def read_one(d: Path) -> dict | None:
    """Which pipeline one dataset's and view's runs read: the isomer stage's cut and the ranking stage's weights."""
    if not (d / f"isomer_rank_{G}_nolib" / "record.json").exists():
        return None
    iso = json.loads((d / "formula_to_isomer" / "record.json").read_text())
    w0 = json.loads((d / f"isomer_rank_{F}_nolib" / "record.json").read_text())["config"]["weights"]
    c1 = json.loads((d / f"isomer_rank_{G}_nolib" / "record.json").read_text())["config"]
    w1, sim = c1["weights"], c1.get("simulated")
    t3 = d / f"isomer_rank_{A}_nolib" / "record.json"
    w3 = json.loads(t3.read_text())["config"]["weights"] if t3.exists() else None
    t4 = d / f"isomer_rank_{D}_nolib" / "record.json"
    c4 = json.loads(t4.read_text())["config"] if t4.exists() else None
    reading_file = d / "reading.json"
    reused = json.loads(reading_file.read_text()).get("reused_from") if reading_file.exists() else None
    return {"formula_stages_reused_from": reused, "isomer_stage": {"version": iso["version"]["stage"], "rule": iso["config"].get("rule", "top"), "top": iso["config"]["top"], "min_share": iso["config"].get("min_share"),
                                                                    "posterior_a": (iso["config"].get("posterior") or {}).get("a"), "git_commit": iso.get("git_commit")},
            "weights": {F: {k: w0[k] for k in ("a", "lambda")}, G: {k: w1[k] for k in ("a", "lambda", "b")},
                        **({A: {k: w3[k] for k in ("a", "lambda", "b", "f", "l", "an")}} if w3 else {}),
                        **({D: {**{k: c4["weights"][k] for k in ("a", "lambda", "b", "c", "f", "l", "an")}, "centring": c4["configuration"].get("centring")}}
                           if c4 else {})},
            "simulated": None if not sim else {k: sim[k] for k in ("c", "top", "adduct", "energy_ev")}}


def pipeline_read(runs: Path) -> dict:
    """Which pipeline the runs read, from the first dataset's records, once every dataset's and view's records are
    checked to name the same isomer-stage cut, ranking weights and GLACIER setting (the code's commit and the paths
    may differ); a run of another pipeline stops the script, since the page would set its reading beside the others."""
    first, where = None, None
    for view in VIEWS:
        for ds in DATASETS:
            got = read_one(runs / ds / view)
            if got is None:
                continue
            same = lambda r: ({k: v for k, v in r["isomer_stage"].items() if k != "git_commit"}, r["weights"], r["simulated"],  # noqa: E731
                              r["formula_stages_reused_from"] is not None)
            if first is None:
                first, where = got, f"{ds} / {view}"
            elif same(got) != same(first):
                raise SystemExit(f"{runs}: {ds} / {view} was read with another pipeline than {where}:\n  {same(got)}\n  against\n  {same(first)}")
    return first or {}


def since_submitted(m: pd.DataFrame, rng) -> dict | None:
    """The current readings against the submitted pipeline's, paired by molecule (the three-spectrum view): its
    formula-only set against today's, its ranker against today's default (the ranker with GLACIER's term) and against
    the set with the fragment and analogue terms: the ranking submitted then against the ones submitted since."""
    f = SUBMITTED / "per_molecule.csv"
    if not f.exists():
        return None
    old = submitted_names(pd.read_csv(f, low_memory=False))
    old = scored(old[old["view"] == VIEWS[0]].set_index(["dataset", "case_id"]))
    new = m.reset_index().set_index(["dataset", "case_id"])
    if set(old.index) != set(new.index):
        return {"error": f"the submitted record holds {len(old)} molecules and this run {len(new)}, not the same ones"}
    old = old.loc[new.index]
    board_stratum = ~new.trained_on.to_numpy() & new.reachable.to_numpy() & (new.n_target_references_surviving.fillna(0) == 0).to_numpy()  # what the board scores most (submission_2026-11-12.md)
    sets = {**{ds: new.index.get_level_values(0) == ds for ds in DATASETS},
            **{f"{ds} / the ranker never saw": (new.index.get_level_values(0) == ds) & ~new.trained_on.to_numpy() for ds in ("casmi2022_transfer", "public_natural_products", "gnps_timstof_stress")},
            **{f"{ds} / never seen, no reference left": (new.index.get_level_values(0) == ds) & board_stratum for ds in ("casmi2022_transfer", "public_natural_products", "gnps_timstof_stress")},
            # the answers an annotated database holds: the part of that stratum the public board has followed (pipeline/results/evaluation/board_moves/)
            "casmi2022_transfer / never seen, no reference left, annotated answer": (new.index.get_level_values(0) == "casmi2022_transfer") & board_stratum
                                                                                  & ~new.pubchem_only.fillna(False).astype(bool).to_numpy()}
    out = {}
    for name, sel in sets.items():
        a, b = old[sel], new[sel]
        out[name] = {"molecules": int(sel.sum()), "answer_among_candidates": [round(float(a.found.mean()), 4), round(float(b.found.mean()), 4)],
                     "candidates_median": [float(a.n_candidates.median()), float(b.n_candidates.median())], "candidates_mean": [round(float(a.n_candidates.fillna(0).mean()), 1), round(float(b.n_candidates.fillna(0).mean()), 1)],
                     **{k: {"submitted": round(float(a[c0].mean()), 4), "now": round(float(b[c1].mean()), 4), "difference": mean_ci(b[c1].to_numpy() - a[c0].to_numpy(), rng)}
                        for k, c0, c1 in ((F, f"b_{F}", f"b_{F}"), (G, f"b_{R}", f"b_{G}"), ("hit@25", f"hit_{R}", f"hit_{G}"),
                                          (f"{F}_library_off", f"rr_{F}_nolib", f"rr_{F}_nolib"), (f"{G}_library_off", f"rr_{R}_nolib", f"rr_{G}_nolib"))},
                     **({k: {"submitted": round(float(a[c0].mean()), 4), "now": round(float(b[c1].mean()), 4), "difference": mean_ci(b[c1].to_numpy() - a[c0].to_numpy(), rng)}
                         for k, c0, c1 in ((A, f"b_{R}", f"b_{A}"), (f"hit@25_{A}", f"hit_{R}", f"hit_{A}"), (f"{A}_library_off", f"rr_{R}_nolib", f"rr_{A}_nolib"))}
                        if f"b_{A}" in b else {}),
                     **({k: {"submitted": round(float(a[c0].mean()), 4), "now": round(float(b[c1].mean()), 4), "difference": mean_ci(b[c1].to_numpy() - a[c0].to_numpy(), rng)}
                         for k, c0, c1 in ((D, f"b_{R}", f"b_{D}"), (f"hit@25_{D}", f"hit_{R}", f"hit_{D}"), (f"{D}_library_off", f"rr_{R}_nolib", f"rr_{D}_nolib"))}
                        if f"b_{D}" in b else {})}
    return out


def means(g: pd.DataFrame, s: str) -> dict:
    """{s: the board-like mean of the set s over g} when the table holds the set's readings, else {}."""
    return {s: round(float(g[f"b_{s}"].mean()), 4)} if f"b_{s}" in g else {}


def mean_ci(x, rng) -> dict:
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    b = rng.choice(x, (BOOT, len(x))).mean(1)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "interval": [round(float(np.quantile(b, 0.025)), 4), round(float(np.quantile(b, 0.975)), 4)]}


def reading(g: pd.DataFrame) -> dict:
    out = {"molecules": int(len(g)), "with_a_spectrum": int((g.n_spectra > 0).sum()), "answer_among_candidates": round(float(g.found.mean()), 4),
           "answer_formula_first": round(float((g.answer_formula_rank == 1).mean()), 4), "candidates_median": float(g.n_candidates.median())}
    for c in CONFIGS:
        if f"place_{c}" not in g:  # a tree written before the set was read
            continue
        p = g[f"place_{c}"]
        out[c] = {"mrr@25": round(float(g[f"rr_{c}"].mean()), 4), **{f"hit@{k}": round(float((p <= k).mean()), 4) for k in (1, 5, 25, 100)}}
    return out


def board_like(g: pd.DataFrame, rng, ranker: str = G) -> dict:
    """The board-like readings of a set of molecules: formula-only, the ranker's set (`ranker`: today's default; the
    submitted pipeline's own ranker in its records) and the fragment and analogue set, and how one factor maps the
    first two and the ranker's hit@25 onto the submitted pipeline's three board readings."""
    v = np.array([g[f"b_{F}"].mean(), g[f"b_{ranker}"].mean(), g[f"hit_{ranker}"].mean()])
    b = np.array([BOARD[F], BOARD[R], BOARD["hit@25"]])
    s = float((v * b).sum() / (v * v).sum()) if (v * v).sum() else float("nan")
    out = {"molecules": int(len(g)), "unreachable_share": round(float((~g.reachable).mean()), 4), F: mean_ci(g[f"b_{F}"], rng), ranker: mean_ci(g[f"b_{ranker}"], rng),
           "hit@25": mean_ci(g[f"hit_{ranker}"], rng), f"{ranker}_minus_{F}": mean_ci(g[f"b_{ranker}"] - g[f"b_{F}"], rng),
           "mrr_given_hit": round(float(v[1] / v[2]), 4) if v[2] else None,
           "scale_to_the_board": round(s, 4), "largest_relative_miss_at_that_scale": round(float(np.abs(s * v / b - 1).max()), 4)}
    if f"b_{A}" in g:
        out.update({A: mean_ci(g[f"b_{A}"], rng), f"hit@25_{A}": mean_ci(g[f"hit_{A}"], rng), f"{A}_minus_{ranker}": mean_ci(g[f"b_{A}"] - g[f"b_{ranker}"], rng),
                    f"mrr_given_hit_{A}": round(float(g[f"b_{A}"].mean() / g[f"hit_{A}"].mean()), 4) if g[f"hit_{A}"].mean() else None})
    if f"b_{D}" in g:
        out.update({D: mean_ci(g[f"b_{D}"], rng), f"hit@25_{D}": mean_ci(g[f"hit_{D}"], rng), f"{D}_minus_{ranker}": mean_ci(g[f"b_{D}"] - g[f"b_{ranker}"], rng),
                    f"mrr_given_hit_{D}": round(float(g[f"b_{D}"].mean() / g[f"hit_{D}"].mean()), 4) if g[f"hit_{D}"].mean() else None})
    return out


SUBMITTED_SUMMARY = {"tier0": F, "tier1": R, "tier1_minus_tier0": f"{R}_minus_{F}"}  # the submitted summary.json's keys, today's names


def submitted_summary() -> dict | None:
    """The submitted pipeline's summary.json, its board-like keys under today's names (SUBMITTED_SUMMARY)."""
    if not (SUBMITTED / "summary.json").exists():
        return None
    sub = json.loads((SUBMITTED / "summary.json").read_text())
    sub["board_like"] = {k: {SUBMITTED_SUMMARY.get(x, x): y for x, y in v.items()} for k, v in sub["board_like"].items()}
    return sub


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def ci(m: dict, signed: bool = False) -> str:
    if not m or "mean" not in m:
        return "-"
    f = "+.3f" if signed else ".3f"
    return f"{m['mean']:{f}} [{m['interval'][0]:{f}}, {m['interval'][1]:{f}}]"


def arrow(c: dict) -> str:
    """A reading of the submitted pipeline -> the same of this one, with the paired difference."""
    return f"{c['submitted']:.3f} → {c['now']:.3f} ({ci(c['difference'], True)})"


TREATED = "__"  # pipeline_readings.py's <reading>__<treatment>: a run beside the standard ones (--q, --annotated-first, --treatment-set)


def treatment_readings(m: pd.DataFrame, rng) -> dict:
    """Each treatment reading of the three-spectrum view against the default set, on the molecules of each dataset that
    hold it, paired by molecule: board-like (twins hidden, an unreachable molecule 0) and with every reference spectrum
    hidden; on CASMI 2022 transfer also the strata the board forecast reads (never seen by the ranker, reachable, no
    reference spectrum left; by the answer's class)."""
    names = sorted({c[len("place_"):-len("_twins")] for c in m.columns if c.startswith("place_") and c.endswith("_twins") and TREATED in c})
    out = {}
    for t in names:
        rows = {}
        for ds in DATASETS:
            g = m[m.dataset == ds]
            if f"place_{t}_twins" not in g or not g[f"place_{t}_twins"].notna().any():  # a dataset the treatment did not run on
                continue  # (a molecule whose answer it did not place keeps NaN there, which reads 0 as an unplaced answer does)
            strata = {"every molecule": g}
            if ds == "casmi2022_transfer":
                never = g[~g.trained_on & g.reachable & (g.n_target_references_surviving.fillna(0) == 0)]
                strata.update({"never seen, no reference spectrum left (the stratum)": never,
                               "the stratum, annotated answer (the key row)": never[never.pubchem_only == False],  # noqa: E712
                               "the stratum, PubChem-only answer": never[never.pubchem_only == True]})  # noqa: E712
            for lab, h in strata.items():
                bt, bd = rr(h[f"place_{t}_twins"]).where(h.reachable, 0.0), h[f"b_{D}"]
                nt, nd = rr(h[f"place_{t}_noref"]).where(h.reachable, 0.0), rr(h[f"place_{D}_noref"]).where(h.reachable, 0.0)
                rows[f"{ds} | {lab}"] = {"molecules": int(len(h)), "default board-like": round(float(bd.mean()), 4), "treatment board-like": round(float(bt.mean()), 4),
                                         "difference board-like": mean_ci(bt - bd, rng), "up": int((bt > bd).sum()), "down": int((bt < bd).sum()),
                                         "hit@25 default": round(float(h[f"hit_{D}"].mean()), 4),
                                         "hit@25 treatment": round(float(((h[f"place_{t}_twins"] <= 25) & h.reachable).mean()), 4),
                                         "default no reference": round(float(nd.mean()), 4), "treatment no reference": round(float(nt.mean()), 4),
                                         "difference no reference": mean_ci(nt - nd, rng)}
        out[t] = {"against": SET_NAMES[D], "rows": rows, "datasets_without_it": [ds for ds in DATASETS if not any(k.startswith(ds + " |") for k in rows)]}
    return out


def render_treatments(rec: dict) -> list:
    """The page's section on the treatment readings (none when the tree holds none)."""
    tr = rec.get("treatments") or {}
    if not tr:
        return []
    L = ["## Treatments read beside the default", "",
         "A treatment is a run of the ranking stage beside the standard ones (pipeline_readings.py `--q`, `--annotated-first` or `--treatment-set`), library off,",
         "assembled under the library conditions as every set is. Each is set against the default set on the same molecules, paired by molecule (95 % bootstrap",
         "interval). No board score belongs to a treatment: none was submitted.", ""]
    for t, v in tr.items():
        L += [f"### `{t}`", "", "| dataset and molecules | n | default, board-like | treatment | difference | up / down | hit@25 | no reference: default, treatment, difference |",
              "|---|---:|---:|---:|---|---|---|---|"]
        for k, r in v["rows"].items():
            ds, lab = k.split(" | ")
            db, dn = r["difference board-like"], r["difference no reference"]
            L.append(f"| {NAMES.get(ds, ds)}, {lab} | {r['molecules']} | {r['default board-like']:.4f} | {r['treatment board-like']:.4f} | "
                     f"{db['mean']:+.4f} [{db['interval'][0]:+.4f}, {db['interval'][1]:+.4f}] | {r['up']} / {r['down']} | "
                     f"{r['hit@25 default']:.3f} → {r['hit@25 treatment']:.3f} | {r['default no reference']:.4f}, {r['treatment no reference']:.4f}, "
                     f"{dn['mean']:+.4f} [{dn['interval'][0]:+.4f}, {dn['interval'][1]:+.4f}] |")
        if v["datasets_without_it"]:
            L.append("")
            L.append("Not read with this treatment: " + ", ".join(NAMES.get(ds, ds) for ds in v["datasets_without_it"]) + ".")
        L.append("")
    return L


def render(rec: dict) -> str:
    """The page, from the summary record alone (and the submitted pipeline's record, for the public board)."""
    sub = submitted_summary()
    ds3 = {ds: v[VIEWS[0]] for ds, v in rec["datasets"].items() if VIEWS[0] in v}
    order = [ds for ds in DATASETS if ds in ds3]
    bl, ex, c22, pipe, since = rec["board_like"], rec["exposure"], rec["casmi2022"], rec.get("pipeline") or {}, rec.get("since_submitted")
    iso, w = pipe.get("isomer_stage", {}), pipe.get("weights", {})
    now = {t: v for t, v in (rec.get("board_current") or {}).items() if t != D or D in w}  # a board score beside the readings of its own pipeline only
    n_all = sum(v["molecules"] for v in ds3.values())
    trained = sum(v["trained_on"] for v in ex["trained_on_by_dataset"].values())
    nf, ng, na, nd = (f"`{SET_NAMES[x]}`" for x in (F, G, A, D))
    has_d = D in w
    named = (ng, na, nd) if has_d else (ng, na)  # the sets with the ranker read here
    listing = lambda xs: ", ".join(xs[:-1]) + " and " + xs[-1]  # noqa: E731
    cut = (f"a formula is handed on while one of its known structures keeps a posterior of at least {iso['min_share']:g}, at most {iso['top']} formulas (the cut by share)"
           if iso.get("rule") == "share" else f"the first {iso.get('top')} formulas with a known structure (the fixed cut)")
    L = ["# The pipeline on the evaluation datasets", "",
         f"{rec['date']}. Written by [`scripts/pipeline_summary.py`](scripts/pipeline_summary.py) from [`pipeline_readings/summary.json`](pipeline_readings/summary.json), so every figure is the",
         "records' unless it is marked **(legacy: path)** or **(board)**; [`pipeline_readings/per_molecule.csv`](pipeline_readings/per_molecule.csv) has one row per molecule and view.",
         "Run the script again whenever the pipeline changes.", "",
         f"**The pipeline read here** is the current one, run over the six [evaluation datasets](README.md): {n_all:,} molecules in the default three-spectrum view, and the",
         "one- and eight-spectrum views of the three small sets. Its stages, and the ranking stage's sets of weights read here",
         "([the names](../../isomer_rank/README.md#the-sets-of-weights)):", "",
         f"- **the isomer stage**: {cut};",
         f"- **{nf}**: the class prior, the literature counts and the formula score, a = {w.get(F, {}).get('a')}, λ = {w.get(F, {}).get('lambda')}; it needs no spectrum model;",
         f"- **{ng}**, the ranking stage's default{' until 17 November 2026' if has_d else ''}: the same terms on the ranker's weights plus the contrastive ranker's cosine, a = {w.get(G, {}).get('a')}, "
         f"λ = {w.get(G, {}).get('lambda')}, b = {w.get(G, {}).get('b')}; the ranker is `sim67`, trained with simulated spectra ([simulated_finetune](../simulated_finetune/README.md)), "
         "in place of the archived `final30` since 12 November 2026; the weights are those of 12 November 2026, fitted on the legacy dev tiers (λ and b chosen by MRR@25 on the "
         "development folds were shipped on 13 November and withdrawn: they scored lower on the board, [ranking_evidence](../isomer_rank/ranking_evidence.md))"
         + ("." if not pipe.get("simulated") else
            f"; and GLACIER's term: each molecule's first {pipe['simulated']['top']} candidates get c = {pipe['simulated']['c']} times GLACIER's "
            "simulated-spectrum cosine ([simulated_feature](../simulated_feature/README.md)). "
            + (f"On the public board the term moved the ranker from 0.348 (sim67 without it, notebook version 8) to {now[G]['public_score']}." if now.get(G) else
               "The board has not scored this pipeline yet: sim67 without the term scored 0.348 (notebook version 8).")),
         (f"- **{na}**: the ranker's terms **without GLACIER's term** plus the fragment terms (f = {w[A]['f']}, l = {w[A]['l']}) and the analogue "
          f"term (an = {w[A]['an']}), each computed from the ranker's score over each molecule's first 100 candidates; the three weights are fitted together, inside each answer's "
          "same-formula, same-class candidates, on the natural-product development datasets ([joint_evidence](../isomer_rank/joint_evidence.md)). They were fitted without GLACIER's "
          "term, so this set runs without it. Its analogue search hides the molecule's own reference spectra here, in every condition.")
         if A in w else None,
         (f"- **{nd}**, the ranking stage's default since the user's decisions of 16 to 17 November 2026 (the candidate \"refit\" of "
          "[the design](../../docs/ranking-stage-decoupled.md), section 7a): the ranker's terms, GLACIER's term (c = "
          f"{w[D]['c']}) and the fragment and analogue terms (f = {w[D]['f']}, l = {w[D]['l']}, an = {w[D]['an']}, the {w[D]['centring']} centring), the three "
          "weights fitted around GLACIER's term on the natural-product development datasets ([combined_set](../isomer_rank/combined_set.md)). Its analogue search "
          "hides the molecule's own reference spectra here, in every condition.") if has_d else None, "",
         "**The pipeline as submitted** (11 November 2026: the isomer stage's fixed cut of 20 formulas and the weights of that day) made the two submissions the public board",
         f"scored, 0.188 with {nf} and 0.264 with the ranker. Its page as written then, with its records, is kept:",
         "[pipeline_readings/submitted_2026-11-11/pipeline_readings.md](pipeline_readings/submitted_2026-11-11/pipeline_readings.md). "
         + ("No submission has been made with the current pipeline, so a board score is set only beside the submitted pipeline's readings. " if not now else
            "**The current pipeline on the board**: " + "; ".join(
                f"`{SET_NAMES[t]}` scored **{v['public_score']}** on {v['date_utc']} UTC (submission {v['ref']}, notebook {v.get('notebook', 'mass-spec-pipeline-submit')} version "
                f"{v['notebook_version']}; predicted {v['predicted']}, range {v['range'][0]} to {v['range'][1]}; the submitted pipeline's ranker scored {rec['board'][R]})"
                for t, v in now.items())
            + ". " + " ".join(f"`{SET_NAMES[t]}` of the current pipeline has not been submitted." for t in (F, G, A) if t not in now and (t != A or A in w))
            + " The submitted pipeline's three board readings stay beside its own readings below. ")
         + " ".join(f"{name[0].upper() + name[1:]} ({v['what']}) scored " + " and ".join(f"{x} with {PREVIOUS_LABEL[t]}" for t, x in v["scores"].items())
                    + f" **(board)**; its page and records are kept: [{v['page']}]({v['page']})." for name, v in (rec.get("board_previous") or {}).items()), "",
         "Nothing was fitted or tuned on these datasets by this page. MRR@25 throughout; intervals are 95 % bootstraps over molecules. The words used:", "",
         "- **library off**: the score alone. **No reference**: the library rule on, every reference spectrum of the molecule hidden. **Twins hidden**: the library rule on, only the",
         "  copies of the molecule's own query acquisitions hidden.",
         "- **board-like**: twins hidden, and a molecule whose structure only the spectral libraries hold scored 0 (on the hidden test such a molecule is in no index).",
         "- **the ranker never saw**: the ranker was not trained on the molecule's measured spectra (`trained_on` false).", ""]

    # ------------------------------------------------------------------------------------------------- summary
    L += ["## Summary", ""]
    if since and "error" not in since:
        lower = [NAMES[k] for k in order for t in (F, G) if since[k][t]["difference"]["interval"][1] < 0]
        gains0 = ", ".join(f"{NAMES[k]} {since[k][F]['difference']['mean']:+.3f}" for k in order)
        gains1 = ", ".join(f"{NAMES[k]} {since[k][G]['difference']['mean']:+.3f}" for k in order)
        gains3 = ", ".join(f"{NAMES[k]} {since[k][A]['difference']['mean']:+.3f}" for k in order if A in since[k])
        gains4 = ", ".join(f"{NAMES[k]} {since[k][D]['difference']['mean']:+.3f}" for k in order if D in since[k])
        L += [f"- **Against the pipeline as submitted**, board-like, paired by molecule: {nf} {gains0}; {ng} against the submitted ranker {gains1}"
              + (f"; {na} against the submitted ranker {gains3}" if gains3 else "") + (f"; {nd} against the submitted ranker {gains4}" if gains4 else "") + ". "
              + ("No dataset reads lower with an interval below zero." if not lower else "Lower with an interval below zero: " + ", ".join(sorted(set(lower))) + "."),
              "  The ranker's figures hold molecules it was trained on; the rows over the molecules it never saw are in the table below."]
    c = bl["casmi2022_transfer"]
    L += [f"- **CASMI 2022 transfer** is the set whose readings matched the public board for the submitted pipeline (one factor, "
          f"{sub['board_like']['casmi2022_transfer']['scale_to_the_board']:.2f}, within {pct(sub['board_like']['casmi2022_transfer']['largest_relative_miss_at_that_scale'])})." if sub else "",
          f"  Board-like it now reads {nf} {c[F]['mean']:.3f}, {ng} {c[G]['mean']:.3f}"
          + (f", {na} {c[A]['mean']:.3f}" if A in c else "")
          + (f", {nd} {c[D]['mean']:.3f}, and the answer among {nd}'s 25 guesses for {pct(c[f'hit@25_{D}']['mean'])}." if D in c else
             f", and the answer among {na}'s 25 guesses for {pct(c[f'hit@25_{A}']['mean'])}." if A in c else
             f", and the answer among the 25 guesses for {pct(c['hit@25']['mean'])}."),
          f"- **The ranker was trained on the measured spectra of {trained:,} of the {n_all:,} molecules.** The ranker's figures on Public natural products and GNPS timsTOF stress are read on the molecules it never saw."]
    pooled = ex["pooled_by_pubmed_records"]
    hurts = "never_seen" in pooled["100+"] and pooled["100+"]["never_seen"]["gain"]["mean"] < 0
    L += [("- **The ranker helps poorly documented answers and hurts famous ones.**" if hurts else "- **The ranker helps poorly documented answers most and famous ones least.**")
          + f" Never-seen molecules, library off, {ng} minus {nf} by the answer's PubMed records: "
          + ", ".join(f"{pm if pm != '0' else 'none'} {pooled[pm]['never_seen']['gain']['mean']:+.2f}" for pm in PM if "never_seen" in pooled[pm]) + ".",
          f"- **CASMI 2022 transfer's misses are answers ranked too low, not answers out of reach**: the answer is among the candidates for {pct(c22['shares']['answer_among_candidates'])} and among {na}'s 25 "
          f"for {pct(c.get(f'hit@25_{A}', c['hit@25'])['mean'])}; of the {c22['found_but_outside_the_25']['molecules']} answers found and outside the 25, {pct(c22['found_but_outside_the_25']['pubchem_only_share'])} are PubChem-only.",
          "- **Enveda natural products and TIMS Bench plant standards** are the 188 molecules of the legacy test-like slice.", ""]
    if now:
        L[-1:-1] = ["- **On the public board** " + " ".join(
            f"{'the' if i == 0 else 'The'} current pipeline's `{SET_NAMES[t]}` scored {v['public_score']} **(board)** (predicted {v['predicted']}, range {v['range'][0]} to {v['range'][1]})"
            + f", against {rec['board'][R]} for the submitted pipeline's ranker ({v['public_score'] - rec['board'][R]:+.3f})." for i, (t, v) in enumerate(now.items()))
            + ((f" {ng}: three changes lie between it and the submitted pipeline's ranker: the cut by share, which alone left the board at 0.264 (notebook version 6); the ranker trained"
                " with simulated spectra, which moved it to 0.348 (versions 7 and 8; [simulated_finetune](../simulated_finetune/README.md)); and GLACIER's term, which moved it to "
                f"{now[G]['public_score']} ([simulated_feature](../simulated_feature/README.md)). The rows over the molecules the ranker never saw that have no reference "
                "spectrum left (the table below) read the three changes together as a gain, smaller than the board's; the whole sets read the cut by share alone as a gain the board "
                "did not show ([why](submission_2026-11-12.md)).") if G in now and pipe.get("simulated") else "")
            + ((f" {na} stands on the ranker without GLACIER's term (0.348) and adds the fragment and analogue terms, their weights fitted together on natural products only "
                "([joint_evidence](../isomer_rank/joint_evidence.md)).")
               + "".join(f" The pipeline of 13 November 2026 (morning) chose the ranker's weights by MRR@25 on development folds that are mostly GNPS timsTOF stress: against the weights of "
                         f"12 November they cost 0.020 on the board, and its fragment and analogue terms added 0.043; the current {na} is {now[A]['public_score'] - v['scores'][A]:+.3f} "
                         "against that pipeline's set with the same terms ([ranking_evidence](../isomer_rank/ranking_evidence.md))."
                         for v in (rec.get("board_previous") or {}).values() if A in v["scores"])
               if A in now else "" if A not in w else f" Its {na} has not been submitted.")
            + (f" {nd} adds to {ng} the fragment, loss and analogue terms fitted around GLACIER's term: {now[D]['public_score'] - now[G]['public_score']:+.3f} on the board, "
               "under the board's noise of 0.03 ([combined_set](../isomer_rank/combined_set.md)); it is the default on the user's decisions of 16 to 17 November 2026."
               if D in now and G in now else "")]

    # ------------------------------------------------------------------------------------------------- how it was run
    L += ["## How it was run", "",
          "[`scripts/pipeline_readings.py`](scripts/pipeline_readings.py) takes each dataset's query file through the spectra step and the three stages before the ranking once",
          f"(`--spectra-state raw`), then runs the ranking stage with the sets {listing((nf, *named))} under three library conditions. This script collates and writes the page.", "",
          "| name here | what the library rule sees |", "|---|---|", "| library off | nothing |",
          "| no reference | every reference spectrum filed under any key of the molecule hidden (`manifests/identity_exclusion.parquet`) |",
          "| twins hidden | only the library rows that are copies of the molecule's own query acquisitions hidden (`manifests/acquisition_twins.parquet`) |", "",
          ("- **The spectra step and the two formula stages were not run again** for this reading: nothing in them has changed since the run of 11 November 2026, so its outputs were\n"
           "  reused (`--reuse`), with its hide files. Only the isomer stage and the ranking stage ran.") if pipe.get("formula_stages_reused_from") else None,
          "- TIMS Bench plant standards and CASMI 2017 publish no adduct; their `__conditional_adducts` files are used, whose adduct is inferred from the answer's mass.",
          f"- The library rule does not depend on the set of weights, so {listing(named)} under a library condition are assembled from {nf}'s promoted candidates and the set's library-off order.",
          f"- The analogue search of {na}" + (f" and {nd}" if has_d else "") + " hides every reference spectrum of the molecule in all three conditions (the `noref` hide file): the hidden test's molecules mostly have none.", ""]

    # ------------------------------------------------------------------------------------------------- per dataset
    L += ["## Per dataset", "",
          "Three spectra offered. \"Among candidates\" is the answer among the known isomers handed to the ranking; \"formula first\" is the answer's formula ranked first of those",
          f"with a known structure. The sets: F = {nf}, G = {ng}, A = {na}" + (f", D = {nd} (the default)" if has_d else "") + ".", "",
          "| dataset | molecules | among candidates | formula first | candidates (median) | " + " | ".join(
              f"{s}{c}" for c in (", library off", ", no reference", ", twins hidden") for s in ("F", "G", "A") + (("D",) if has_d else ()))
          + f" | {'D' if has_d else 'A'} hit@25, twins hidden |",
          "|---|---:|---:|---:|---:|" + "---:|" * (3 * (4 if has_d else 3) + 1)]
    for ds in order:
        v = ds3[ds]
        top = D if has_d else A
        L.append(f"| {NAMES[ds]} | {v['molecules']:,} | {v['answer_among_candidates']:.3f} | {v['answer_formula_first']:.3f} | {v['candidates_median']:,.0f} | "
                 + " | ".join(f"{v[k]['mrr@25']:.3f}" if k in v else "-" for k in (f"{s}_{c}" for c in ("nolib", "noref", "twins") for s in (F, G, A) + ((D,) if has_d else ())))
                 + f" | {v[f'{top}_twins']['hit@25'] if f'{top}_twins' in v else float('nan'):.3f} |")
    lib = {NAMES[k]: n for k, n in (rec.get("library_only_molecules") or {}).items() if n}
    L += ["", "This table counts a structure that no database other than the spectral libraries is known to hold as findable, because the isomer index holds it ("
          + ", ".join(f"{n:,} of {k}" for k, n in lib.items()) + "); the board-like tables count it as a miss.", ""]

    # ------------------------------------------------------------------------------------------------- against the submitted pipeline
    if since and "error" not in since:
        L += ["## Against the pipeline as submitted", "",
              "The same molecules under the pipeline of 11 November 2026 → under the current one, paired by molecule: the difference with its 95 % interval. The sets are",
              f"board-like; \"library off\" is the score alone. **{listing(named)} are set against the submitted pipeline's ranker**: the ranking "
              "submitted then against the ones submitted since.", "",
              f"| set | molecules | answer among the candidates | candidates (median) | {nf} | {ng} | {na} | " + (f"{nd} | " if has_d else "")
              + f"hit@25 ({ng}) | hit@25 ({na}) | " + (f"hit@25 ({nd}) | " if has_d else "") + f"{nf}, library off | {ng}, library off | {na}, library off |"
              + (f" {nd}, library off |" if has_d else ""),
              "|---|---:|---|---|" + "---|" * (11 if has_d else 8)]
        for k, v in since.items():
            name = NAMES.get(k) or (NAMES[k.split(" / ")[0]] + (", the molecules the ranker never saw" if k.endswith("the ranker never saw") else
                                                               ", **never seen, no reference spectrum left, annotated answer**" if k.endswith("annotated answer") else
                                                               ", **never seen and no reference spectrum left**"))
            L.append(f"| {name} | {v['molecules']:,} | {pct(v['answer_among_candidates'][0])} → {pct(v['answer_among_candidates'][1])} | {v['candidates_median'][0]:,.0f} → {v['candidates_median'][1]:,.0f} | "
                     + " | ".join(arrow(v[t]) if t in v else "-" for t in ((F, G, A, D, "hit@25", f"hit@25_{A}", f"hit@25_{D}", f"{F}_library_off", f"{G}_library_off",
                                                                                     f"{A}_library_off", f"{D}_library_off") if has_d else
                                                                                    (F, G, A, "hit@25", f"hit@25_{A}", f"{F}_library_off", f"{G}_library_off", f"{A}_library_off"))) + " |")
        L += ["", "What changed between the two: the isomer stage's cut and the ranking weights fitted on its lists "
              "([formula_to_isomer/posterior_cut.md](../formula_to_isomer/posterior_cut.md)); the ranker, `sim67` in place of `final30`, with its weights refitted "
              "([simulated_finetune](../simulated_finetune/README.md)); since 13 November 2026 GLACIER's simulated-spectrum term in the default set "
              f"([simulated_feature](../simulated_feature/README.md)); {na}, the fragment and analogue terms on the ranker's score without GLACIER's term "
              "([joint_evidence](../isomer_rank/joint_evidence.md))" + (f"; and {nd}, the default since 17 November 2026, GLACIER's term and those terms together "
                                                                         "([combined_set](../isomer_rank/combined_set.md))" if has_d else "") + ".", "",
              "**To judge what a change will do on the public board, read the rows \"never seen and no reference spectrum left\"**, CASMI 2022 transfer's first: the molecules within reach",
              "that the ranker was not trained on and that have no reference spectrum left once their own copies are hidden. Most of the hidden test is of that kind. The whole-dataset rows",
              "gain mostly on molecules with a reference spectrum or a trained-on ranker, and that gain did not show on the board",
              "([what the submission of 12 November 2026 taught](submission_2026-11-12.md)). **Of CASMI 2022 transfer's rows, read the one of the annotated answers**: of the",
              "board's eight moves between the nine pipelines it scored, the six that use no GLACIER simulation followed about 0.57 of the gain on those, within 0.01; the two",
              "that use GLACIER's simulations (the ranker retrained with them, GLACIER's term) moved the board more than that, and the gain on the PubChem-only answers of the",
              "same molecules forecast the board neither way ([the record](board_moves/board_moves.md)).", ""]

    # ------------------------------------------------------------------------------------------------- the public board
    def board_rows(src: dict, keys, scale: bool) -> list[str]:
        out = []
        for k in keys:
            v = src[k]
            name = NAMES.get(k) or k.replace(k.split(" / ")[0], NAMES[k.split(" / ")[0]])
            if scale:
                out.append(f"| {name} | {v['molecules']:,} | {pct(v['unreachable_share'])} | {ci(v[F])} | {ci(v[R])} | {ci(v['hit@25'])} | {ci(v[f'{R}_minus_{F}'], True)} | "
                           f"{v['mrr_given_hit']:.2f} | {v['scale_to_the_board']:.2f} | {pct(v['largest_relative_miss_at_that_scale'])} |")
            elif has_d:
                out.append(f"| {name} | {v['molecules']:,} | {pct(v['unreachable_share'])} | {ci(v[F])} | {ci(v[G])} | {ci(v.get(A))} | {ci(v.get(D))} | {ci(v.get(f'hit@25_{D}'))} | "
                           f"{ci(v.get(f'{D}_minus_{G}'), True)} | {v.get(f'mrr_given_hit_{D}') or float('nan'):.2f} |")
            else:
                out.append(f"| {name} | {v['molecules']:,} | {pct(v['unreachable_share'])} | {ci(v[F])} | {ci(v[G])} | {ci(v.get(A))} | {ci(v.get(f'hit@25_{A}'))} | "
                           f"{ci(v.get(f'{A}_minus_{G}'), True)} | {v.get(f'mrr_given_hit_{A}') or float('nan'):.2f} |")
        return out
    head = [f"| set | molecules | out of reach | {nf} | the ranker | hit@25 | the ranker − {nf} | MRR when hit | scale | largest miss |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    head_now = ([f"| set | molecules | out of reach | {nf} | {ng} | {na} | {nd} | hit@25 ({nd}) | {nd} − {ng} | MRR when hit ({nd}) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
                if has_d else
                [f"| set | molecules | out of reach | {nf} | {ng} | {na} | hit@25 ({na}) | {na} − {ng} | MRR when hit ({na}) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    b = rec["board"]
    L += ["## Beside the public board", "",
          f"The board: {nf} {b[F]}, the ranker {b[R]} **(board)**, hit@25 about {b['hit@25']} ([shuffle probe](../isomer_rank/shuffle_probe.md)). **Those three scores are the submitted",
          "pipeline's**, so they are set beside its readings. \"Scale\" is the one factor that best maps a set's three board-like readings onto the board's, and \"largest miss\" what is left",
          "at that factor.", ""]
    if sub:
        L += ["**The pipeline as submitted** ([its record](pipeline_readings/submitted_2026-11-11/summary.json)):", "", *head, *board_rows(sub["board_like"], [k for k in order], True),
              f"| **the board** | | | **{b[F]}** | **{b[R]}** | **{b['hit@25']}** | {b[R] - b[F]:+.3f} | {b[R] / b['hit@25']:.2f} | | |", ""]
        s22 = sub["board_like"]["casmi2022_transfer"]
        L += [f"CASMI 2022 transfer is the one set that maps onto the board with one factor: × {s22['scale_to_the_board']:.2f} it gives {s22['scale_to_the_board'] * s22[F]['mean']:.3f}, "
              f"{s22['scale_to_the_board'] * s22[R]['mean']:.3f} and {s22['scale_to_the_board'] * s22['hit@25']['mean']:.3f}. The other sets are too easy in level and wrong in shape.", ""]
    L += ["**The current pipeline**, the same board-like readings" + (" (no board score exists for it):" if not now else ":"), "", *head_now, *board_rows(bl, list(bl), False)]
    if now:
        L.append("| **the board, the current pipeline** | | | " + " | ".join(f"**{now[t]['public_score']}**" if t in now else "not submitted" for t in (F, G, A) + ((D,) if has_d else ()))
                 + " | | | |")
    L.append("")
    if sub:
        k = sub["board_like"]["casmi2022_transfer"]["scale_to_the_board"]
        L += [f"At the factor that mapped the submitted pipeline's CASMI 2022 readings onto the board ({k:.2f}), the current pipeline's CASMI 2022 readings project to {k * c[F]['mean']:.3f} under {nf}, "
              f"{k * c[G]['mean']:.3f} under {ng}" + (f", {k * c[A]['mean']:.3f} under {na}" if A in c else "") + (f" and {k * c[D]['mean']:.3f} under {nd}" if D in c else "")
              + f": a projection from one dataset of {c['molecules']} molecules."
              " The board has read above this projection since the ranker learned from simulated spectra."
              + "".join(f" The board gave `{SET_NAMES[t]}` **{v['public_score']}**: {v['public_score'] - k * c[t]['mean']:+.3f} against the projection and {v['public_score'] - rec['board'][R]:+.3f} against the "
                        f"submitted pipeline's ranker, {rec['board'][R]}." for t, v in now.items()), ""]

    # the archived pipeline
    arch = c22["the_archived_pipeline_on_its_392_new_molecules"]
    ours = bl.get("casmi2022_transfer / absent from train, reference and MassSpecGym")
    L += ["### Beside the archived pipeline", "",
          "The archived pipeline was read on CASMI 2022's 392 molecules outside the cleaned table (legacy: `results/benchmark/casmi2022/README.md`) and on the board (legacy:",
          f"`results/kaggle/submissions.csv`). Ours is the {ours['molecules'] if ours else '-'} of those enrolled here that are absent from every corpus, board-like.", "",
          "| method | CASMI 2022, new molecules | public board |", "|---|---:|---:|",
          f"| archived: library search alone (`cosine_padded`) | {arch['cosine_padded']['casmi']:.3f} | {arch['cosine_padded']['board']} |"]
    if sub:
        so = sub["board_like"]["casmi2022_transfer / absent from train, reference and MassSpecGym"]
        L.append(f"| ours as submitted: {nf} | {ci(so[F])} | {b[F]} |")
    L.append(f"| ours now: {nf} | {ci(ours[F]) if ours else '-'} | {now[F]['public_score'] if F in now else 'no submission'} |")
    L.append(f"| archived: the same ranker with a prior (S4 `merge_prior`) | {arch['S4 merge_prior']['casmi']:.3f} | {arch['S4 merge_prior']['board']} |")
    if sub:
        L.append(f"| ours as submitted: the ranker | {ci(so[R])} | {b[R]} |")
    L += [f"| ours now: {ng} | {ci(ours[G]) if ours else '-'} | {now[G]['public_score'] if G in now else 'no submission'} |",
          f"| ours now: {na} | {ci(ours.get(A)) if ours else '-'} | {now[A]['public_score'] if A in now else 'no submission'} |",
          (f"| ours now: {nd} | {ci(ours.get(D)) if ours else '-'} | {now[D]['public_score'] if D in now else 'no submission'} |" if has_d else None),
          f"| archived: trees with fragment, simulated-spectrum and analogue signals (`combined3`) | {arch['combined3']['casmi']:.3f} | {arch['combined3']['board']} |",
          f"| archived: the same, regrouped training (S1) | {arch['S1 (combined3_regroup_top300)']['casmi']:.3f} | {arch['S1 (combined3_regroup_top300)']['board']} |", "",
          f"The ranker's set is where the archived pipeline's S4 was; what the archive added after that was worth +0.13 on both. {na} adds two of the archive's evidence families "
          "(fragments and analogues) as terms of the same score rather than as features of trees.", ""]

    # ------------------------------------------------------------------------------------------------- exposure
    L += ["## The ranker's training exposure", "",
          "The shipped ranker, `sim67` (since 12 November 2026; before it the archived `final30`), was trained on the cleaned table without the 5,806 keys of the legacy tiers, as",
          "`final30` was (legacy: `results/ranker/final30.json`), and on simulated spectra of 815,245 annotated structures without a library spectrum, none of them a molecule of the",
          "cleaned table ([simulated_finetune](../simulated_finetune/README.md)). For every molecule of these datasets, \"in a legacy tier\" equals membership of that list, so",
          "**trained on** is: in the cleaned table and not in a legacy tier. `per_molecule.csv` has the `trained_on` column. A molecule never trained on can still have had a simulated",
          "spectrum of its structure in training (191 of CASMI 2022 transfer's 468 answers are in the simulated list).", "",
          "| dataset | molecules | trained on | never seen |", "|---|---:|---:|---:|"]
    for ds in order:
        v = ex["trained_on_by_dataset"][ds]
        L.append(f"| {NAMES[ds]} | {v['molecules']:,} | {v['trained_on']:,} | {v['molecules'] - v['trained_on']:,} |")
    L += ["", f"Library off, {nf} → {ng} (the paired gain):", "", "| dataset | never seen | trained on |", "|---|---|---|"]
    for ds in order:
        v = ex["all_molecules_by_dataset"][ds]
        cell = lambda x: f"{x[f'{F}_nolib']:.3f} → {x[f'{G}_nolib']:.3f}, {ci(x['gain_nolib'], True)} ({x['molecules']:,})" if x else "-"  # noqa: E731
        if v.get("never_seen") and v.get("trained_on"):
            L.append(f"| {NAMES[ds]} | {cell(v.get('never_seen'))} | {cell(v.get('trained_on'))} |")
    L += ["", "The two columns differ in documentation as well as in exposure, so the comparison is made within documentation strata. Reachable molecules whose answer is among the",
          "candidates, pooled over the six datasets, library off:", "",
          f"| the answer's PubMed records | never seen: molecules | {nf} | {ng} | gain | trained on: molecules | {nf} | {ng} | gain |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for pm, lab in zip(PM, ("none", "1 to 9", "10 to 99", "100 or more")):
        x, y = pooled[pm].get("never_seen"), pooled[pm].get("trained_on")
        cells = lambda z: f"{z['molecules']:,} | {z[F]:.3f} | {z[G]:.3f} | {ci(z['gain'], True)}" if z else "- | - | - | -"  # noqa: E731
        L.append(f"| {lab} | {cells(x)} | {cells(y)} |")
    L += ["", "The clean evidence for the current checkpoint is the molecules it never saw. For a ranker retrained on the datasets' folds, every molecule becomes usable.", ""]

    # ------------------------------------------------------------------------------------------------- CASMI 2022
    sh = c22["shares"]
    L += ["## What CASMI 2022 transfer says the misses are", "", f"| CASMI 2022 transfer, all {ds3['casmi2022_transfer']['molecules']} | |", "|---|---:|",
          f"| answers with no PubMed record | {pct(sh['no_pubmed_record'])} |", f"| PubChem-only answers | {pct(sh['pubchem_only'])} |", f"| no reference spectrum left | {pct(sh['no_reference_left'])} |",
          f"| never seen by the ranker | {pct(sh['never_seen_by_the_ranker'])} |", f"| answer among the candidates | {pct(sh['answer_among_candidates'])} |",
          f"| answer's formula ranked first | {pct(sh['answer_formula_first'])} |", "", "Board-like, by the answer's class and documentation:", "",
          f"| | molecules | among candidates | {nf} | {ng} | {na} | " + (f"{nd} | " if has_d else "") + f"hit@25 ({na}) | hit@100 ({na}) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if has_d else "")]
    dcell = lambda v: f" {v[D]:.3f} |" if has_d and D in v else (" - |" if has_d else "")  # noqa: E731
    for k, lab in (("annotated", "annotated answers"), ("pubchem_only", "PubChem-only answers")):
        v = c22["by_class"][k]
        L.append(f"| {lab} | {v['molecules']} | {v['found']:.3f} | {v[F]:.3f} | {v[G]:.3f} | {v[A]:.3f} |{dcell(v)} {v['hit@25']:.3f} | {v['hit@100']:.3f} |")
    for pm, lab in zip(PM, ("no PubMed record", "1 to 9", "10 to 99", "100 or more")):
        v = c22["by_pubmed_records"][pm]
        L.append(f"| {lab} | {v['molecules']} | | {v[F]:.3f} | {v[G]:.3f} | {v[A]:.3f} |{dcell(v)} {v['hit@25']:.3f} | |")
    for k, v in c22["by_subgroup"].items():
        lab = {"Analyticon": "AnalytiCon (natural products)", "Emolcules": "eMolecules (commercial)"}.get(k, k)
        L.append(f"| {lab} | {v['molecules']} | {v['found']:.3f} | {v[F]:.3f} | {v[G]:.3f} | {v[A]:.3f} |{dcell(v)} | |")
    fo = c22["found_but_outside_the_25"]
    L += ["", f"- {fo['molecules']} answers are among the candidates and outside {na}'s 25. {pct(fo['pubchem_only_share'])} of them are PubChem-only, the median rank of their formula is "
          f"{fo['answer_formula_rank_median']:.0f}, and {fo['molecules'] - fo['within_100']} are beyond place 100. The formula is right; the structure loses among its isomers.",
          "- **What this does to the shuffle probe's reading.** The probe gave a hit@25 of about 0.54 on the board for the submitted pipeline, first read as 28 to 40 % of the test in no",
          "  database. On CASMI 2022 transfer nearly every answer is in the index and many still miss the 25, so a known molecule ranked below 25 explains most of such misses; read against",
          "  this set, about 12 % of the test is out of reach ([the submitted pipeline's page](pipeline_readings/submitted_2026-11-11/pipeline_readings.md)).", ""]

    # ------------------------------------------------------------------------------------------------- the number of spectra
    if rec.get("views"):
        L += ["## The number of spectra, and the library rule", "", "The same molecules offered one, three and eight spectra. Paired differences in MRR@25.", "",
              f"| | molecules | spectra used (1 / 3 / 8 offered) | {ng}, library off: 3 − 1 | {nf}, twins hidden: 3 − 1 | {ng}, twins hidden: 3 − 1 | {ng}, twins hidden: 8 − 3 | answer first, {nf}, twins hidden (1 / 3 / 8) |",
              "|---|---:|---|---:|---:|---:|---:|---|"]
        for ds, v in rec["views"].items():
            t31, t83, ms, af = v["three_minus_one, molecules with several spectra"], v["eight_minus_three"], v["mean_spectra"], v[f"answer_first_under_{F}_twins"]
            L.append(f"| {NAMES[ds]} | {ds3[ds]['molecules']} | {ms['up_to_1_spectrum']:.2f} / {ms['up_to_3_spectra']:.2f} / {ms['up_to_8_spectra']:.2f} | {ci(t31[f'{G}_nolib'], True)} | {ci(t31[f'{F}_twins'], True)} | "
                     f"{ci(t31[f'{G}_twins'], True)} | {ci(t83[f'{G}_twins'], True)} | {pct(af['up_to_1_spectrum'])} / {pct(af['up_to_3_spectra'])} / {pct(af['up_to_8_spectra'])} |")
        n31 = ", ".join(f"{v['three_minus_one, molecules with several spectra'][f'{G}_nolib']['n']}" for v in rec["views"].values())
        L += ["", f"\"3 − 1\" is over the molecules with more than one spectrum ({n31}).", "",
              "- The library rule promotes a candidate at a *mean* cosine of 0.7 over the query spectra, and each further spectrum can pull a true match's mean under the cut-off. Where the",
              f"  \"{nf}, twins hidden: 3 − 1\" column is below zero, that is what it shows: the open question on the rule (mean or best spectrum).", ""]

    # ------------------------------------------------------------------------------------------------- other readings
    g = rec["gnps_chemistry_groups"]
    gl = {"confirmed_multiplex_product": "confirmed multiplex products", "multiplex_related_structure": "multiplex-related", "other_or_unresolved_provenance": "other provenance"}
    L += ["## Other readings", "",
          "- **GNPS timsTOF stress by chemistry group**, board-like: "
          + "; ".join(f"{gl.get(k, k)} ({v['molecules']:,}; {pct(v['reachable'])} reachable) {v[F]:.3f} → {v[G]:.3f} → {v[A]:.3f}"
                      + (f" → {v[D]:.3f}" if D in v else "") for k, v in g.items())
          + f" ({nf} → {ng} → {na}" + (f" → {nd}" if has_d else "") + ").",
          "- **The formula stages** rank the answer's formula first for " + ", ".join(f"{pct(ds3[k]['answer_formula_first'])} of {NAMES[k]}" for k in order)
          + ". GNPS precursors are written to three decimals; Public natural products' precursors are mostly calculated, which flatters the formula stages there.", ""]

    # ------------------------------------------------------------------------------------------------- for a combiner
    c22cls, c22pm = c22["by_class"], c22["by_pubmed_records"]
    L += ["## For a combiner", "", "Notes for work on a combiner that trusts the literature counts when they exist and the ranker when they do not.", "",
          "- **Judge it on molecules the ranker never saw** (`trained_on` false in `per_molecule.csv`). On the others the cosine is in-sample and a combiner will learn to trust it too much.",
          f"- **The size of the prize.** Never-seen molecules, library off, by the answer's PubMed records: {nf} reads "
          + " / ".join(f"{pooled[pm]['never_seen'][F]:.3f}" for pm in PM if "never_seen" in pooled[pm]) + f" and {ng} "
          + " / ".join(f"{pooled[pm]['never_seen'][G]:.3f}" for pm in PM if "never_seen" in pooled[pm]) + ". Taking the better set per stratum is the least a combiner should reach.",
          "- **CASMI 2022 transfer is the yardstick, and it is an external check.** The datasets keep it outside routine fitting (`fold = external_check`). Read a finished candidate on it; do",
          f"  not fit or tune on it. Its board-like figures to beat: {ng} {ci(c[G])}, hit@25 {c['hit@25']['mean']:.3f}; by class, annotated {c22cls['annotated'][G]:.3f} and PubChem-only "
          f"{c22cls['pubchem_only'][G]:.3f}; by PubMed records " + " / ".join(f"{c22pm[pm][G]:.3f}" for pm in PM) + ".",
          f"- **What the board rewards.** {pct(sh['no_pubmed_record'])} of CASMI 2022 transfer's answers have no PubMed record and {pct(sh['pubchem_only'])} are PubChem-only. The larger loss is the",
          "  PubChem-only answer ranked below its annotated isomers: the class prior gives the PubChem-only class one third.",
          "- **Where the per-candidate data are** (gitignored, on the box): `<runs>/<dataset>/<view>/` of the checkout that ran `pipeline_readings.py` (this summary's `runs`).",
          "  - `formula_to_isomer/candidates.parquet`: every candidate with `formula_rank`, `formula_llr`, the source flags and the literature counts; `formulas.parquet` and",
          "    `molecules.parquet` there have each formula's posterior and the molecule's confidence.",
          f"  - `isomer_rank_{G}_nolib/ranked.parquet`: the best 100 per molecule under {ng} with `score`, `prior`, `formula`, `spectral` and `simulated`. "
          f"`isomer_rank_{F}_nolib/` is the same under {nf}.",
          f"  - `isomer_rank_{F}_twins/` and `isomer_rank_{F}_noref/`: the library rule's promotions (`promoted`, `library_cosine`) under the two hiding conditions.",
          f"- **Folds.** `fold` is the datasets' global molecule fold (0 to 4, or `external_check`). The weights of {nf} and the ranker are fitted on the legacy dev tiers. {na}'s three evidence",
          "  weights are fitted on the never-seen molecules of Enveda natural products, TIMS Bench plant standards and Public natural products (`pipeline/isomer_rank/fit.py --fit",
          "  fragments`), so those rows are read here with weights fitted on them (their out-of-fold readings are [joint_evidence](../isomer_rank/joint_evidence.md)'s).",
          f"  GNPS timsTOF stress, CASMI 2022 transfer and CASMI 2017 take no part in any fit of {na}.", ""]

    L += render_treatments(rec)

    # ------------------------------------------------------------------------------------------------- caveats, reproduce
    L += ["## Caveats", "",
          "- CASMI 2022 transfer has 468 molecules, Orbitrap spectra where the test is timsTOF, and adducts taken from the organiser's key. The factor that maps it onto the board was fitted to",
          "  three board readings of the submitted pipeline that are not independent, one of them with a standard error of 0.055 to 0.078.",
          "- The archived pipeline's CASMI figures are on 392 molecules under its own conditions; ours are on the molecules of those enrolled here.",
          "- The ranker's 3,000 validation molecules count as trained on here.", "- TIMS Bench plant standards and CASMI 2017 are read with adducts inferred from the answer's mass.",
          "- Public natural products' precursors are mostly calculated, not measured.", "",
          "## Reproduce", "", "```sh",
          ".venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_readings.py --processes 16      # all six, three spectra",
          ".venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_readings.py --view up_to_1_spectrum \\",
          "    --datasets enveda_natural_products casmi2017 casmi2022_transfer                              # and --view up_to_8_spectra",
          ".venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_summary.py                      # summary.json, per_molecule.csv, this page", "```", "",
          "`--reuse <an earlier run's tree>` runs only the isomer stage and the ranking when the formula stages are unchanged; `--evaluation`, `--index`, `--reference`, `--library`,",
          "`--ranker` and `--glacier` name the inputs when they are not under this checkout's `build/`; `--cosines` reads the ranker's cosines from the caches of",
          f"`pipeline/isomer_rank/cosine_cache.py` and `--structures` names {na}'s fingerprint table. The whole run takes about 45 minutes on 16 free processes."]
    return "\n".join(x for x in L if x is not None) + "\n"


def relink(text: str, page: Path, out_dir: Path) -> str:
    """The page's relative links, written for the standard page's place, rewritten for a page written elsewhere (a
    branch's reading): each still points at the same file, and the links to the standard records (summary.json,
    per_molecule.csv) at this run's records. The standard page and records come back unchanged."""
    page_dir, records = page.resolve().parent, {OUT.resolve() / n: out_dir.resolve() / n for n in ("summary.json", "per_molecule.csv")}

    def fix(m):
        target = m.group(1)
        if re.match(r"[A-Za-z][A-Za-z0-9+.-]*:|#|/", target):
            return m.group(0)
        path, hash_, anchor = target.partition("#")
        full = Path(os.path.normpath(PAGE.parent.resolve() / path))
        full = records.get(full, full)
        return f"]({os.path.relpath(full, page_dir)}{hash_}{anchor})"
    return re.sub(r"\]\(([^)\s]+)\)", fix, text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RUNS), help="the evaluation runs (default %(default)s)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="where summary.json and per_molecule.csv go (default %(default)s: by the branch)")
    ap.add_argument("--page", default=str(DEFAULT_PAGE), help="the page (default %(default)s: by the branch); 'none' writes no page")
    args = ap.parse_args()
    from pipeline.isomer_rank import weights as W
    if W.DEFAULT != SET_NAMES[D]:  # the page's text and tables are written around D as the default set
        raise SystemExit(f"the ranking stage's default set is {W.DEFAULT!r} (the user's decisions of 18 and 21 November 2026), and this script still writes its page and "
                         f"records around {SET_NAMES[D]!r} as the default (D, CONFIGS, BOARD_CURRENT, render). pipeline_readings.py already runs the defaults "
                         "of 18 and 21 November 2026 as a fifth and a sixth set; extend this script to read them (their columns place_<label>_<condition>; "
                         "the board scores 0.420 of submission 58508813 and 0.425 of submission 58660446) before a page is written. Nothing was written.")
    runs, out_dir = Path(args.runs), Path(args.out)
    rng = np.random.default_rng(0)
    d = load(runs)
    m = d[d.view == VIEWS[0]]
    rec = {"what": "the pipeline's sets of weights formula-only, ranker-glacier, ranker-fragments-analogues and ranker-glacier-fragments-analogues (the default) over the "
                   "evaluation datasets (pipeline/results/evaluation/scripts/pipeline_readings.py), collated",
           "date": datetime.date.today().isoformat(), "runs": str(runs), "pipeline": pipeline_read(runs),
           "library_only_molecules": {ds: int((~g.reachable).sum()) for ds, g in m.groupby("dataset", sort=False)},
           "configurations": {F: "formula-only: the class prior, the literature counts and the formula score",
                              G: "ranker-glacier, the default until 17 November 2026: formula-only's terms on the ranker's weights, the contrastive ranker's cosine "
                                 "and GLACIER's term (`pipeline.simulated`)",
                              A: "ranker-fragments-analogues: the ranker's terms without GLACIER's, the fragment terms and the analogue term (the analogue search with "
                                 "the molecule's own reference spectra hidden)",
                              D: "ranker-glacier-fragments-analogues, the default since the user's decisions of 16 to 17 November 2026: the ranker's terms, GLACIER's "
                                 "term and the fragment, loss and analogue terms, f, l and an fitted around GLACIER's term (the equal centring)",
                              "nolib": "library rule off", "noref": "every reference spectrum of the molecule hidden", "twins": "the query's own library twins hidden"},
           "board": BOARD, "board_current": BOARD_CURRENT, "board_previous": BOARD_PREVIOUS, "datasets": {}, "board_like": {}, "views": {}}
    for (ds, view), g in d.groupby(["dataset", "view"], sort=False):
        rec["datasets"].setdefault(ds, {})[view] = reading(g)

    c22 = m[m.dataset == "casmi2022_transfer"]
    sets = {**{ds: m[m.dataset == ds] for ds in DATASETS},
            "casmi2022_transfer / the ranker never saw": c22[~c22.trained_on],
            "casmi2022_transfer / absent from train, reference and MassSpecGym": c22[c22.absent_train_reference_msg.astype(bool)],
            "gnps_timstof_stress / the ranker never saw": m[(m.dataset == "gnps_timstof_stress") & ~m.trained_on],
            "public_natural_products / the ranker never saw": m[(m.dataset == "public_natural_products") & ~m.trained_on]}
    rec["board_like"] = {k: board_like(g, rng) for k, g in sets.items()}

    # the ranker's exposure
    f = m[m.reachable & m.found].assign(gain=lambda x: x[f"rr_{G}_nolib"] - x[f"rr_{F}_nolib"])
    rec["exposure"] = {
        "trained_on_by_dataset": {ds: {"molecules": int(len(g)), "trained_on": int(g.trained_on.sum())} for ds, g in m.groupby("dataset", sort=False)},
        "population": "reachable molecules whose answer is among the candidates; library off",
        "pooled_by_pubmed_records": {pm: {("trained_on" if t else "never_seen"): {"molecules": int(len(g)), F: round(float(g[f"rr_{F}_nolib"].mean()), 4), G: round(float(g[f"rr_{G}_nolib"].mean()), 4),
                                                                                 "gain": mean_ci(g.gain, rng)}
                                          for t, g in f[f.pm == pm].groupby("trained_on")} for pm in PM},
        "by_dataset_and_pubmed_records": {ds: {pm: {("trained_on" if t else "never_seen"): {"molecules": int(len(h)), "gain": round(float(h.gain.mean()), 4)} for t, h in g[g.pm == pm].groupby("trained_on")}
                                               for pm in PM} for ds, g in f.groupby("dataset", sort=False)},
        "all_molecules_by_dataset": {ds: {("trained_on" if t else "never_seen"): {"molecules": int(len(h)), f"{F}_nolib": round(float(h[f"rr_{F}_nolib"].mean()), 4), f"{G}_nolib": round(float(h[f"rr_{G}_nolib"].mean()), 4),
                                                                                 "gain_nolib": mean_ci(h[f"rr_{G}_nolib"] - h[f"rr_{F}_nolib"], rng), f"{F}_twins": round(float(h[f"rr_{F}_twins"].mean()), 4),
                                                                                 f"{G}_twins": round(float(h[f"rr_{G}_twins"].mean()), 4)} for t, h in g.groupby("trained_on")}
                                     for ds, g in m.groupby("dataset", sort=False)}}

    # CASMI 2022: what the misses are
    miss = c22[c22.found & ~(c22[f"place_{A}_twins"] <= 25)]  # the misses of ranker-fragments-analogues (notebook version 12; the default was submitted too)
    rec["casmi2022"] = {
        "shares": {"no_pubmed_record": round(float((c22.pm == "0").mean()), 4), "pubchem_only": round(float(c22.pubchem_only.mean()), 4),
                   "no_reference_left": round(float((c22.n_target_references_surviving.fillna(0) == 0).mean()), 4), "never_seen_by_the_ranker": round(float((~c22.trained_on).mean()), 4),
                   "answer_among_candidates": round(float(c22.found.mean()), 4), "answer_formula_first": round(float((c22.answer_formula_rank == 1).mean()), 4)},
        "by_class": {("pubchem_only" if k else "annotated"): {"molecules": int(len(g)), "found": round(float(g.found.mean()), 4), F: round(float(g[f"b_{F}"].mean()), 4), G: round(float(g[f"b_{G}"].mean()), 4),
                                                             A: round(float(g[f"b_{A}"].mean()), 4), **means(g, D), "hit@25": round(float(g[f"hit_{A}"].mean()), 4),
                                                             "hit@100": round(float((g[f"place_{A}_twins"] <= 100).mean()), 4)} for k, g in c22.groupby("pubchem_only")},
        "by_pubmed_records": {pm: {"molecules": int(len(g)), F: round(float(g[f"b_{F}"].mean()), 4), G: round(float(g[f"b_{G}"].mean()), 4), A: round(float(g[f"b_{A}"].mean()), 4),
                                   **means(g, D), "hit@25": round(float(g[f"hit_{A}"].mean()), 4)} for pm in PM for g in [c22[c22.pm == pm]]},
        "by_subgroup": {str(k): {"molecules": int(len(g)), "found": round(float(g.found.mean()), 4), "answer_formula_first": round(float((g.answer_formula_rank == 1).mean()), 4),
                                 F: round(float(g[f"b_{F}"].mean()), 4), G: round(float(g[f"b_{G}"].mean()), 4), A: round(float(g[f"b_{A}"].mean()), 4), **means(g, D)}
                         for k, g in c22.groupby("challenge_subgroups")},
        "found_but_outside_the_25": {"molecules": int(len(miss)), "within_100": int((miss[f"place_{A}_twins"] <= 100).sum()), "pubchem_only_share": round(float(miss.pubchem_only.mean()), 4),
                                     "answer_formula_rank_median": float(miss.answer_formula_rank.median())},
        "the_archived_pipeline_on_its_392_new_molecules": {"source": "legacy-pipeline/results/benchmark/casmi2022/README.md; boards from legacy-pipeline/results/kaggle/submissions.csv",
                                                            "cosine_padded": {"casmi": 0.040, "board": 0.169}, "S4 merge_prior": {"casmi": 0.198, "board": 0.253},
                                                            "combined3": {"casmi": 0.297, "board": 0.359}, "S1 (combined3_regroup_top300)": {"casmi": 0.331, "board": 0.387}}}

    gn = m[m.dataset == "gnps_timstof_stress"]
    rec["gnps_chemistry_groups"] = {str(k): {"molecules": int(len(g)), "reachable": round(float(g.reachable.mean()), 4), "found": round(float(g.found.mean()), 4),
                                             F: round(float(g[f"b_{F}"].mean()), 4), G: round(float(g[f"b_{G}"].mean()), 4), A: round(float(g[f"b_{A}"].mean()), 4), **means(g, D),
                                             "hit@25": round(float(g[f"hit_{A}"].mean()), 4)} for k, g in gn.groupby("gnps_chemistry_group")}

    # the number of spectra offered: the same molecules under three views
    for ds in DATASETS:
        t = {v: d[(d.dataset == ds) & (d.view == v)] for v in VIEWS}
        if any(len(x) == 0 for x in t.values()):
            continue
        a, b, c = t["up_to_1_spectrum"], t["up_to_3_spectra"], t["up_to_8_spectra"]
        several = b.index[b.n_spectra > 1]
        rec["views"][ds] = {
            "mean_spectra": {v: round(float(x.n_spectra.mean()), 2) for v, x in t.items()},
            "three_minus_one, molecules with several spectra": {cfg: mean_ci((b[f"rr_{cfg}"] - a[f"rr_{cfg}"].reindex(b.index)).loc[several], rng)
                                                                for cfg in CONFIGS if all(f"rr_{cfg}" in x for x in (a, b, c))},
            "eight_minus_three": {cfg: mean_ci(c[f"rr_{cfg}"].reindex(b.index) - b[f"rr_{cfg}"], rng) for cfg in CONFIGS if all(f"rr_{cfg}" in x for x in (a, b, c))},
            f"answer_first_under_{F}_twins": {v: round(float((x[f"place_{F}_twins"] == 1).mean()), 4) for v, x in t.items()}}

    rec["since_submitted"] = since_submitted(m, rng)
    rec["treatments"] = treatment_readings(m, rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(rec, indent=1) + "\n")
    extra = [c for c in d.columns if c.startswith("place_") and TREATED in c and c not in CSV_COLUMNS]  # the treatments' places (pipeline_readings.py)
    d.reset_index()[["case_id", *(c for c in CSV_COLUMNS if c in d.columns), *sorted(extra)]].to_csv(out_dir / "per_molecule.csv", index=False)
    if args.page != "none":
        Path(args.page).parent.mkdir(parents=True, exist_ok=True)
        Path(args.page).write_text(relink(render(rec), Path(args.page), out_dir))
        print(f"wrote {args.page}")
    print(json.dumps({k: {x: v[x] if not isinstance(v[x], dict) else v[x].get("mean") for x in ("molecules", F, G, "hit@25", "scale_to_the_board", "largest_relative_miss_at_that_scale")}
                      for k, v in rec["board_like"].items()}, indent=1))


if __name__ == "__main__":
    main()
