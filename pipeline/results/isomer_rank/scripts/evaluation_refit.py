"""Weights of the ranking stage fitted on the evaluation datasets (pipeline/isomer_rank/fit.py --fit ranker --population
evaluation, --fit fragments), read on them against the shipped `ranker` set, paired by molecule.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/evaluation_refit.py run --runs R --spectra-runs S --caches C \
      --weights W [--evaluation E] [--variants shipped unseen split] [--datasets ...] [--out O] [--processes N]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/evaluation_refit.py report --runs R --spectra-runs S \
      [--evaluation E] [--out O] [--external VARIANT] [--variants ...] [--base shipped] [--name evaluation_refit]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/evaluation_refit.py fragments --variants shipped --runs R \
      --spectra-runs S [--fragments F] [--datasets ...] [--processes N] [--centring probability|equal]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/evaluation_refit.py analogues --variants shipped --runs R \
      --spectra-runs S [--analogues A] [--reference F] [--structures T] [--datasets ...] [--processes N] [--centring ...]

run     per variant and dataset, the ranking stage with the library off, over the evaluation run's candidates
        (R/<dataset>/<view>/formula_to_isomer, pipeline_readings.py) and the spectra its chain read
        (S/<dataset>/<view>/spectra), the cosines read from the dataset's cache (C/<dataset>, cosine_cache.py) and the
        variant's per-molecule weights (W/<variant>/<dataset>.parquet, whose columns name its scorers; `shipped`: the
        shipped set `ranker`), never with GLACIER's term (the evidence terms and their fit read the ranker's score
        without it), into O/<variant>/<dataset>/isomer_rank_nolib. A variant whose weights carry f and l (fit.py
        --fit fragments writes joint_frag) adds the fragment terms, and one that also carries an (joint_ana) the
        analogue term, its search with the molecule's own reference spectra hidden. A run already there is kept.
fragments  per dataset, the fragment terms of each molecule's first candidates in a ranker variant's runs
        (fragment_term.table; a run of a tree written before 14 November 2026 is read under its old name,
        fit.ranker_run), centred by --centring (default probability, the shipped sets'), into F/<dataset>.parquet:
        what the evidence fit reads.
analogues  the same for the analogue term (analogue_term.table, the molecule's own reference spectra hidden), into
        A/<dataset>.parquet.
report  per molecule, the place of the first accepted answer as the evaluation runner reads it (pipeline_readings.py's
        `orders` and `per_molecule`, imported, with the variant's library-off order in place of the default set's;
        under a library condition, formula-only's promoted candidates of that condition, from R, then that order),
        with pipeline_summary.py's `trained_on`, `reachable` and board-like columns. Each variant against `shipped`,
        paired by molecule (2,000 bootstrap resamples, seed 0), per development dataset and stratum: every molecule; the
        molecules the ranker never saw; those of them with no reference spectrum left (n_target_references_surviving 0)
        and reachable, the stratum the public board scores most (pipeline/results/evaluation/submission_2026-11-12.md);
        and the never seen with a PubChem-only answer. The development datasets are read on folds 0 to 4 only, where
        every molecule's weights were fitted without its fold. --external VARIANT also reads CASMI 2022 transfer and
        CASMI 2017 for that variant and the base: the external check, read once for a finished change and never chosen
        on. --base names the variant the others are set against (default `shipped`). Writes
        pipeline/results/isomer_rank/<name>.json and .md (--name, default evaluation_refit), and O/per_molecule_<name>.parquet.

`shipped` is checked against the committed reading of the current pipeline
(pipeline/results/evaluation/pipeline_readings/per_molecule.csv), and the page says what the counts show. Since 13
November 2026 that reading's default set (ranker-glacier) holds GLACIER's term and `shipped` does not, so its places
differ there.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_to_isomer import ROOT  # noqa: E402
from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import DEV, RESULTS  # noqa: E402
from pipeline.isomer_rank.fit import DEV_DATASETS, EXTERNAL_DATASETS, VIEW  # noqa: E402
from pipeline.results.evaluation.scripts import pipeline_readings as readings  # noqa: E402
from pipeline.results.evaluation.scripts import pipeline_summary as summary  # noqa: E402
from pipeline.isomer_rank.fit import RANKER_RUN, ranker_run  # noqa: E402

OUT = DEV / "evaluation" / "refit"
STAGE_DIR = RANKER_RUN  # a variant's run with the library off (fit.py reads it under this name)
READ_AS = f"{readings.label(readings.GLACIER_SET)}_nolib"  # the runner's reading the variant's order takes the place of (the default set's when this was written)
COMMITTED = ROOT / "pipeline" / "results" / "evaluation" / "pipeline_readings" / "per_molecule.csv"
BOOT, SEED = 2000, 0
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}
STRATA = {"all": "every molecule", "never_seen": "the ranker never saw",
          "board_stratum": "never seen, no reference spectrum left, reachable", "never_seen_pubchem_only": "never seen, PubChem-only answer",
          "board_stratum_annotated": "never seen, no reference spectrum left, reachable, annotated answer"}
READINGS = {f"b_{summary.G}": "the ranker's set, board-like", f"rr_{summary.G}_nolib": "the ranker's set, library off", f"hit_{summary.G}": "hit@25, board-like"}


def stage_run(variant: str, ds: str, a, log) -> float:
    from pipeline.isomer_rank import stage
    o = Path(a.out) / variant / ds / STAGE_DIR
    if (o / "record.json").exists():
        log(f"{o}: there")
        return 0.0
    t = time.time()
    # the shipped variant runs the set `ranker`, without GLACIER's term, asked for by name: the default set would add the term,
    # and the evidence terms and their fit read the ranker's score without it
    weights = "ranker" if variant == "shipped" else Path(a.weights) / variant / f"{ds}.parquet"
    analogues = variant != "shipped" and "an" in pq.read_schema(weights).names
    if variant != "shipped" and "c" in pq.read_schema(weights).names:
        raise SystemExit(f"{weights}: a variant here runs without GLACIER's term, and this file holds its weight c")
    extra = {} if not analogues else {"analogue_reference": a.reference, "analogue_hide": Path(a.runs) / ds / VIEW / "hide_noref.parquet", "structures": a.structures}
    stage.run(Path(a.runs) / ds / VIEW / "formula_to_isomer", Path(a.spectra_runs) / ds / VIEW / "spectra", o, reference=None, weights=weights,
              cosines=Path(a.caches) / ds, log=lambda m: None, threads=a.processes, processes=a.processes, **extra)
    log(f"{variant} / {ds}: {time.time() - t:.0f} s")
    return round(time.time() - t, 1)


@contextlib.contextmanager
def variant_from(run_dir: Path, keep: int = 100):
    """While open, the evaluation runner reads the default set's library-off order (READ_AS) from the variant's run
    `run_dir`, cut to the runner's 100; every other reading from the evaluation run as before."""
    original = readings.ranked

    def ranked(out, name):
        if name != READ_AS:
            return original(out, name)
        return pq.read_table(run_dir / STAGE_DIR / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"],
                             filters=[("rank", "<=", keep)]).to_pandas()

    readings.ranked = ranked
    try:
        yield
    finally:
        readings.ranked = original


def molecules(variant: str, ds: str, a) -> pd.DataFrame:
    """The per-molecule table of one variant and dataset, as pipeline_readings.py writes it, with pipeline_summary.py's
    columns."""
    run = Path(a.runs) / ds / VIEW
    with variant_from(Path(a.out) / variant / ds):
        o = readings.orders(run)
    d = readings.per_molecule(ds, run, o, spectra=Path(a.spectra_runs) / ds / VIEW / "spectra", evaluation=a.evaluation)
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d = summary.scored(d)
    d["variant"] = variant
    d.index.name = "case_id"
    return d


def strata(d: pd.DataFrame) -> dict:
    never = ~d.trained_on.to_numpy()
    board = never & d.reachable.to_numpy() & (d.n_target_references_surviving.fillna(0) == 0).to_numpy()
    pubchem_only = d.pubchem_only.fillna(False).astype(bool).to_numpy()
    return {"all": np.ones(len(d), bool), "never_seen": never, "board_stratum": board, "never_seen_pubchem_only": never & pubchem_only,
            "board_stratum_annotated": board & ~pubchem_only}


def paired(base: np.ndarray, new: np.ndarray) -> dict:
    """The paired difference with its interval; the resamples depend only on the number of molecules, so every reading
    and variant of a stratum shares them."""
    x = new - base
    if len(x) == 0:
        return {"n": 0}
    idx = np.random.default_rng(SEED).integers(0, len(x), (BOOT, len(x)))
    m = x[idx].mean(1)
    return {"n": int(len(x)), "base": round(float(base.mean()), 4), "new": round(float(new.mean()), 4), "difference": round(float(x.mean()), 4),
            "interval": [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)],
            "higher": int((x > 0).sum()), "lower": int((x < 0).sum())}


def compare(per: pd.DataFrame, variants: list, datasets: list, development_only: bool, base_name: str = "shipped") -> dict:
    out = {}
    for ds in datasets:
        base = per[(per.variant == base_name) & (per.dataset == ds)]
        if development_only:
            base = base[base.fold.astype(str) != "external_check"]
        out[ds] = {}
        for v in variants:
            if v == base_name:
                continue
            new = per[(per.variant == v) & (per.dataset == ds)].loc[base.index]
            out[ds][v] = {}
            for s, sel in strata(base).items():
                out[ds][v][s] = {r: paired(base[r].to_numpy()[sel], new[r].to_numpy()[sel]) for r in READINGS}
    return out


def check_shipped(per: pd.DataFrame) -> dict:
    """The shipped variant's places against the committed reading of the current pipeline, and whether that reading's
    default set held GLACIER's term (the shipped variant runs without it, so its places then differ)."""
    c = pd.read_csv(COMMITTED, low_memory=False)
    c = c[c["view"] == VIEW].set_index(["dataset", "case_id"])
    s = per[per.variant == "shipped"].reset_index().set_index(["dataset", "case_id"])
    c = c.loc[s.index]
    out = {}
    for cfg in (f"{summary.G}_nolib", f"{summary.G}_twins", f"{summary.G}_noref"):
        x, y = s[f"place_{cfg}"], c[f"place_{cfg}"]
        out[cfg] = int(((x != y) & ~(x.isna() & y.isna())).sum())
    summary_file = COMMITTED.parent / "summary.json"
    glacier = bool(((json.loads(summary_file.read_text()).get("pipeline") or {}).get("simulated"))) if summary_file.exists() else None
    return {"molecules": int(len(s)), "places_differing": out, "committed_default_has_glacier_term": glacier}


def shipped_sentence(check: dict) -> str:
    """What the shipped variant's check shows, in words: the counts decide the sentence."""
    differing = check["places_differing"]
    head = f"The shipped variant (the set `ranker`, without GLACIER's term) against the committed reading of the current pipeline: {check['molecules']:,} molecules"
    if not any(differing.values()):
        return f"{head}, the same places in every configuration ({differing}): it reproduces that reading."
    why = (" The committed reading's default set holds GLACIER's term and this variant does not, so places are expected to differ; the check does not "
           "show that the runs reproduce it." if check.get("committed_default_has_glacier_term", check.get("committed_tier1_has_glacier_term")) else
           " The committed reading's default set has no GLACIER term, so the runs do not reproduce it: find out why before reading the comparisons below.")
    return f"{head}, places differing {differing}.{why}"


def fmt(r: dict) -> str:
    if not r.get("n"):
        return "–"
    lo, hi = r["interval"]
    return f"{r['base']:.3f} → {r['new']:.3f} ({r['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}])"


def markdown(rec: dict, name: str = "evaluation_refit") -> str:
    fit = rec["fit"]
    title = {"evaluation_refit": "# The ranker's weights fitted on the evaluation datasets"}.get(name, f"# The ranking variants on the evaluation datasets ({name})")
    joint = any(v.startswith("joint_") for v in fit)
    L = [title, "",
         f"{rec['date']}. Written by [`scripts/evaluation_refit.py`](scripts/evaluation_refit.py) from [`{name}.json`]({name}.json); the fits are "
         + ("[`fit_evidence_evaluation.json`](fit_evidence_evaluation.json) (`pipeline/isomer_rank/fit.py --fit fragments`) and, for the variants "
            "of 12 and 13 November, the dated records [`fit_tier1_evaluation.json`](fit_tier1_evaluation.json), [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json) and "
            "[`fit_tier3_evaluation.json`](fit_tier3_evaluation.json)." if joint else
            "[`fit_tier1_evaluation.json`](fit_tier1_evaluation.json) and, for the fragment terms, [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json) "
            "(`pipeline/isomer_rank/fit.py --fit ranker --population evaluation`)."), "",
         ("**What changed.** The `ranker` set keeps the weights fitted on the legacy dev tiers (the pipeline of notebook version 8). `joint_ana` is the set "
          "ranker-fragments-analogues on them: the fragment terms and the analogue term, each computed from the ranker's score alone over its first 100 candidates, "
          "their three weights fitted together inside each answer's same-formula, same-class candidates, on the natural-product development datasets (Enveda natural "
          "products, TIMS Bench plant standards, Public natural products); GNPS timsTOF stress is read and not fitted on. `mrr_frag_ana`, where it appears, is the "
          "set with those terms submitted on 13 November 2026 (notebook version 9): the ranker's weights chosen by MRR@25 on every development dataset, then each "
          "further weight fitted on the score before it. Every development molecule is read with weights fitted without its fold." if joint else
          "**What changed.** The three weights of the `ranker` set (a on the formula score, λ on the literature counts, b on the ranker's cosine) were fitted on the legacy dev "
          "tiers. Here they are fitted on the development folds of the evaluation datasets (folds 0 to 4 of Enveda natural products, TIMS Bench plant standards, Public "
          "natural products and GNPS timsTOF stress), by the same conditional logistic regression, weighted to the same documentation mix, with `sim67`'s cosines. "
          "Every development molecule is read with weights fitted without its fold."), "",
         "| variant | what the fit reads | a | λ | b | b_seen | f | l | an | molecules | mean log-probability of the answer |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    sh = rec["shipped_weights"]
    L.append(f"| shipped | the legacy dev tiers (`weights.py`) | {sh['a']} | {sh['lambda']} | {sh['b']} | | | | | {sh['molecules']:,} | |")
    for v, f in fit.items():
        al = f["all"]
        L.append(f"| {v} | {f['what']} | {al.get('a', '(the ranker set)')} | {al.get('lambda', '')} | {al.get('b', '')} | {al.get('b_seen', '')} | {al.get('f', '')} | "
                 f"{al.get('l', '')} | {al.get('an', '')} | {al['molecules']:,} | {al.get('mean_log_probability_of_the_answer', '(chosen by MRR@25: ' + str(al.get('mix_weighted_mrr25')) + ')')} |")
    if rec.get("check_shipped"):
        L += ["", shipped_sentence(rec["check_shipped"]), ""]
    else:
        L.append("")
    for part, title in (("development", "## The development folds (out of fold)"), ("external", "## The external check (read once)")):
        if part not in rec["readings"]:
            continue
        L += [title, "", f"MRR@25 (hit@25 where named), {rec['base']} → variant (the paired difference [95 % interval]).", ""]
        for ds, by_v in rec["readings"][part].items():
            for v, by_s in by_v.items():
                L += [f"**{NAMES[ds]}, {v}**", "", "| stratum | molecules | " + " | ".join(READINGS.values()) + " |", "|---|---:|" + "---|" * len(READINGS)]
                for s, by_r in by_s.items():
                    n = next(iter(by_r.values())).get("n", 0)
                    L.append(f"| {STRATA[s]} | {n:,} | " + " | ".join(fmt(by_r[r]) for r in READINGS) + " |")
                L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("run", "fragments", "analogues", "report"))
    ap.add_argument("--runs", default=str(ROOT / "build" / "evaluation_runs"), help="pipeline_readings.py's output tree of the current pipeline")
    ap.add_argument("--spectra-runs", default=None, help="the tree holding each dataset's spectra step (default: --runs; a --reuse run reads its base's)")
    ap.add_argument("--caches", default=str(DEV / "evaluation" / "cosines"))
    ap.add_argument("--weights", default=str(DEV / "evaluation" / "weights"))
    ap.add_argument("--fragments", default=str(DEV / "evaluation" / "fragments"))
    ap.add_argument("--analogues", default=str(DEV / "evaluation" / "analogues"))
    ap.add_argument("--reference", default=None, help="the analogue term: the reference file of its search (default the stage's)")
    ap.add_argument("--structures", default=None, help="the analogue term: the library molecules' fingerprints (default analogue.py's)")
    ap.add_argument("--evaluation", default=None)
    ap.add_argument("--variants", nargs="+", default=["shipped", "unseen", "split"])
    ap.add_argument("--base", default="shipped", help="report: the variant every other is set against")
    ap.add_argument("--name", default="evaluation_refit", help="report: the stem of the page and record written")
    ap.add_argument("--datasets", nargs="+", default=list(DEV_DATASETS), choices=DEV_DATASETS + EXTERNAL_DATASETS)
    ap.add_argument("--external", default=None, help="report: also read the external check for this variant (and the base); run it first")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--centring", default="probability", choices=("probability", "equal"),
                    help="fragments, analogues: the centring of the terms (pipeline/isomer_rank/shortlist.py; default probability, the shipped sets')")
    a = ap.parse_args()
    a.spectra_runs = a.spectra_runs or a.runs
    t0 = time.time()
    log = lambda m: print(f"{m} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731
    if a.action == "run":
        for v in a.variants:
            for ds in a.datasets:
                stage_run(v, ds, a, log)
        return
    if a.action == "fragments":
        from pipeline.isomer_rank import fragment_term
        Path(a.fragments).mkdir(parents=True, exist_ok=True)
        for v in a.variants:
            for ds in a.datasets:
                t = fragment_term.table(ranker_run(Path(a.out) / v, ds), Path(a.spectra_runs) / ds / VIEW / "spectra", processes=a.processes, log=log,
                                        centring=a.centring)
                t.to_parquet(Path(a.fragments) / f"{ds}.parquet", index=False)
        return
    if a.action == "analogues":
        from pipeline.isomer_rank import analogue as A
        from pipeline.isomer_rank import analogue_term
        from pipeline.isomer_rank import REFERENCE_DIR
        Path(a.analogues).mkdir(parents=True, exist_ok=True)
        index = A.AnalogueIndex(a.reference or REFERENCE_DIR, log=log)
        for v in a.variants:
            for ds in a.datasets:
                t = analogue_term.table(ranker_run(Path(a.out) / v, ds), Path(a.spectra_runs) / ds / VIEW / "spectra", index, a.structures,
                                        hide=Path(a.runs) / ds / VIEW / "hide_noref.parquet", processes=a.processes, log=log, centring=a.centring)
                t.to_parquet(Path(a.analogues) / f"{ds}.parquet", index=False)
        return
    fits = {}
    for f in ("fit_tier1_evaluation.json", "fit_tier2_evaluation.json", "fit_tier3_evaluation.json", "fit_evidence_evaluation.json"):
        if (RESULTS / f).exists():
            rec_f = json.loads((RESULTS / f).read_text())
            if "variants" in rec_f:
                fits.update({v: {"what": x["what"], "all": x["all"], "spread_between_folds": x["spread_between_folds"]} for v, x in rec_f["variants"].items()})
            elif "sets" in rec_f or "tiers" in rec_f:  # the evidence weights, each set's fitted together inside comparison sets (a dated record names tiers)
                base = rec_f.get("ranker") or rec_f["tier1"]
                for set_name, x in (rec_f.get("sets") or {{"2": "ranker-fragments", "3": "ranker-fragments-analogues"}[t]: v for t, v in rec_f["tiers"].items()}).items():
                    fits[x["variant"]] = {"what": f"{set_name}: its evidence weights fitted together inside the answer's formula and class, on the natural-product "
                                                  "development datasets' molecules the ranker never saw (the count: comparison sets)",
                                          "all": {**{k: base[k] for k in ("a", "lambda", "b")}, **x["all"], "molecules": x["all"]["sets"],
                                                  "mean_log_probability_of_the_answer": f"{x['all']['mean_log_probability_of_the_answer_within_its_set']} (within its set)"},
                                          "spread_between_folds": x["spread_between_folds"]}
            else:
                name = Path(rec_f["weights_out"]).parent.name
                fits[name] = {"what": ("with the analogue term: " if "tier 3" in rec_f["what"] else "with the fragment terms: ") + rec_f["molecules_read"], "all": rec_f["all"], "spread_between_folds": rec_f["spread_between_folds"]}
    variants = list(a.variants)
    if a.base not in variants:
        variants = [a.base] + variants
    frames = [molecules(v, ds, a) for v in variants for ds in DEV_DATASETS]
    external = []
    if a.external:
        external = [a.base, a.external]
        frames += [molecules(v, ds, a) for v in external for ds in EXTERNAL_DATASETS]
    per = pd.concat(frames)
    log(f"{len(per):,} rows read")
    per.to_parquet(Path(a.out) / f"per_molecule_{a.name}.parquet")
    from pipeline.isomer_rank import weights as W
    rec = {"what": f"the ranking variants on the evaluation datasets, each set against {a.base} (pipeline/results/isomer_rank/scripts/evaluation_refit.py)",
           "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "view": VIEW, "runs": a.runs, "out": a.out, "base": a.base,
           "shipped_weights": {**{k: W.COMBINER["ranker"][k] for k in ("a", "lambda", "b")}, "molecules": W.COMBINER["ranker"]["provenance"]["molecules"],
                               "record": W.COMBINER["ranker"]["provenance"]["record"]},
           "fit": {v: fits[v] for v in variants if v in fits},
           "check_shipped": check_shipped(per) if "shipped" in variants else None,
           "readings": {"development": compare(per, variants, list(DEV_DATASETS), development_only=True, base_name=a.base)},
           "strata": STRATA, "readings_named": READINGS, "bootstrap": {"resamples": BOOT, "seed": SEED}}
    if external:
        rec["readings"]["external"] = compare(per, external, list(EXTERNAL_DATASETS), development_only=False, base_name=a.base)
    (RESULTS / f"{a.name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    (RESULTS / f"{a.name}.md").write_text(markdown(rec, a.name))
    log(f"wrote {RESULTS / (a.name + '.md')}; shipped check {rec['check_shipped']}")


if __name__ == "__main__":
    main()
