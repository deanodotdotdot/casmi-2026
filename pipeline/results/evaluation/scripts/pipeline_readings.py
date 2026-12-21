"""The current pipeline over the evaluation datasets: where each enrolled molecule's answer lands under four sets of
weights of the ranking stage (pipeline/isomer_rank/weights.py): formula-only (the prior and the formula fit),
ranker-glacier (the ranker and GLACIER's term; the default until 17 November 2026), ranker-fragments-analogues (the
ranker and the fragment, loss and analogue terms; the set ranker-fragments, without the analogue term, is read in
pipeline/results/isomer_rank/evaluation_joint.md) and ranker-glacier-fragments-analogues (GLACIER's term and the
fragment, loss and analogue terms together: the default since the user's decisions of 16 to 17 November 2026), with the
library off, with the query's own library twins hidden, and with every reference spectrum of the molecule hidden.

  .venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_readings.py --datasets enveda_natural_products \
      [--view up_to_3_spectra] [--out build/evaluation_runs[/branches/<branch>]] [--processes 16] [--check-reconstruction]
      [--reuse RUNS] [--evaluation DIR] [--index DIR] [--reference DIR] [--library FILE] [--ranker FILE]
      [--cosines DIR ...] [--structures FILE] [--simulations DIR ...] [--glacier FILE]
      [--simulation-cache DIR | --no-simulation-cache] [--q Q | --annotated-first]

--reuse names the output tree of an earlier run of this script: the spectra step's and the two formula stages' outputs
are read from it (<RUNS>/<dataset>/<view>/spectra and formula_rank), with its hide files, and only the isomer stage and
the ranking stage run. Use it when a change leaves the formula stages as they were. The other path options name the
evaluation build, the isomer index, the reference spectra, the cleaned library, the ranker's checkpoint and GLACIER's
(--glacier) when they are not the shared inputs' (pipeline/paths.py: the main checkout's build/, from a worktree too).
--simulations names GLACIER's stores of simulations it reads before simulating (default: this box's,
pipeline/isomer_rank/simulated.py STORES, those that exist), and what it simulates is appended to GLACIER's cache
(default: this checkout's build/glacier/cache/MH_35eV; --simulation-cache names another; --no-simulation-cache: none),
so that a structure is simulated once for every later run.

--q Q (another class share for the PubChem-only candidates than the shipped one third) or --annotated-first (its limit
at 0: pipeline/isomer_rank/stage.py) adds a treatment: after the standard runs (read, not run again, when they are
there) the default set (weights.DEFAULT) runs at that share with the library off, as the reading
`<set>__share_0p15` (`--q 0.15`) or `<set>__annotated_first`, into isomer_rank_<reading>_nolib beside the others; under
the library conditions it is assembled as every set is. per_molecule.parquet holds every treatment's places found in
the tree (place_<reading>_<condition>); reading.json's summary holds the standard readings only. Used by the
experiment of pipeline/docs/pubchem-only-share.md. `--treatment-set NAME` adds another shipped set of weights as a
treatment the same way, as the reading `<NAME's label>__set` (library off; assembled under the library conditions as
every set is), with `--treatment-cosines ROOT ...` its cosine caches (one root per checkpoint of the set, in its order:
<ROOT>/<dataset>) and `--treatment-datasets` the datasets it runs on (default every one read); the others hold no
such reading, and reading.json names the datasets that skipped it.

--out defaults to this checkout's build/evaluation_runs/ on main, as before, and to
build/evaluation_runs/branches/<branch>/ on any other branch (pipeline/paths.py, runs_dir), so that runs on two branches
never write the same tree; a dataset's directory is locked while a run writes it (pipeline/paths.py, lock). The standard
page of 14 November 2026 was written from the runs in build/compare/new/ of the ranking-stage-decoupled worktree (its
summary.json names them).

A stage output already under --out is read, not run again, only when its record matches what this run would use: for
the isomer stage the index, the cut and the formula scores it read; for each ranking-stage run the contract, the set of
weights and its weights, q, the cut-off and the number kept, GLACIER's term (on or off, its weight, the candidates it
covers and GLACIER's checkpoint), the centring of the fragment and analogue terms and the pooling of the ranker's cosine
(a record written before they were named reads as the probability centring and the weighted mean, the only ones then),
the ranker's checkpoint, the candidates (their index and the isomer stage's commit),
the spectra file (SHA-256), the reference spectra (their files' SHA-256, or none), the hide file (SHA-256) and, with the
analogue term, its search's reference, hide file and structure table. On any difference the script stops and names it:
a rerun would replace a reading that may be another pipeline's evidence, and the hour that GNPS timsTOF stress takes
should be spent on purpose. Use a new --out, or remove the stale directory. Not compared: the cosine cache and
GLACIER's stores and cache (each holds the values the stage would compute, and the stage checks the cosine cache
against its inputs), and the code's own commit (a code change that moves the output without moving these settings is
not seen: run such a change into a new --out).

Per dataset and view (the `__conditional_adducts` file for the two datasets that publish no adduct):

  1. the spectra step and the three stages before the ranking, once (pipeline/run.py's order, `--spectra-state raw`,
     the precision inferred per molecule as the evaluation README runs it; the isomer stage with its default cut);
  2. two hide files for the library rule, in the ranking stage's own format (molecule_id, observation_key):
       twins   every cleaned-library row the dataset's manifest names a twin of any pool acquisition of the case
               (manifests/acquisition_twins.parquet): the design's `reference_available` condition
       noref   every cleaned-library row filed under any key of the case (manifests/identity_exclusion.parquet): the
               molecule has no reference spectrum at all
  3. the ranking stage: formula-only with the library off, with `twins` and with `noref`; every other set with
     the library off. The library rule does not depend on the set of weights (candidates at a mean cosine of 0.7 or more
     first, by that cosine; the rest by the score), so the other sets under `twins` and `noref` are put together from
     formula-only's promoted candidates under that condition and the set's library-off order. The analogue search
     reads the reference file with the `noref` hide file in every condition: a molecule's own spectra are never its
     analogues, as the hidden test's molecules mostly have none (conservative for the molecules with references,
     which the library rule mostly places first anyway). `--check-reconstruction` also runs the default set
     (weights.DEFAULT) with `twins` and compares. `--cosines DIR [DIR ...]` reads the ranker's cosines from DIR/<dataset>, one DIR per checkpoint
     (pipeline/isomer_rank/cosine_cache.py, of the three-spectrum view's candidates) in place of computing them; the
     stage refuses a cache of other candidates.
  4. one row per case of the primary denominator: the place of the first accepted answer under each of the
     readings (the set's name with `-` as `_`, then the condition: place_formula_only_twins, place_ranker_glacier_nolib,
     ...; within the 100 the stage keeps), whether it is among the candidates and under which formula rank, and the
     judge-side strata of population.parquet.

Reads the judge-side tables (answers, population, manifests) of build/evaluation only after the stages have run; the
held-out list's molecules are not in these datasets (the build excludes every protected identity). Writes
<out>/<dataset>/<view>/ (the stages' directories, isomer_rank_<reading>/, the hide files, per_molecule.parquet,
reading.json).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_to_isomer import INDEX_DIR  # noqa: E402
from pipeline.isomer_rank import REFERENCE_DIR  # noqa: E402
from pipeline.isomer_rank import weights as W  # noqa: E402
from pipeline.paths import INPUTS, lock, runs_dir  # noqa: E402

CONDITIONAL = ("timsbench_plant_standards", "casmi2017")  # they publish no adduct: the answer-mass inferred files
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "casmi2017", "casmi2022_transfer", "public_natural_products", "gnps_timstof_stress")
FORMULA_ONLY, GLACIER_SET, ANALOGUES_SET, GLACIER_ANALOGUES_SET = "formula-only", "ranker-glacier", "ranker-fragments-analogues", "ranker-glacier-fragments-analogues"
# the default from the user's decision of 18 November 2026 to that of 21 November 2026 (public board 0.420): the mean cosine of three checkpoints,
# the substructure analogue form, the natural-product share and the two columns inside the annotated class (npflag, npobt)
VENDOR_SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
# the default since the user's decision of 21 November 2026 (public board 0.425): the vendor set with the checkpoint final30B in place of final30 in the
# mean of three and the fragment term's water rule on (up to 2 waters); nothing fitted
WATER_FINAL30B_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
SETS = (FORMULA_ONLY, GLACIER_SET, ANALOGUES_SET, GLACIER_ANALOGUES_SET, VENDOR_SET, WATER_FINAL30B_SET)  # the sets of weights read (pipeline/isomer_rank/weights.py)
DEFAULT_SET = W.DEFAULT  # the ranking stage's default set
if DEFAULT_SET not in SETS:
    raise SystemExit(f"the ranking stage's default set {DEFAULT_SET!r} is not among the sets read here {SETS}: add it")
CONDITIONS = ("nolib", "twins", "noref")


def label(name: str) -> str:
    """A set's name as it is written in the readings' directories and columns: ranker-glacier -> ranker_glacier."""
    return name.replace("-", "_")


CONFIGS = tuple(f"{label(s)}_{c}" for s in SETS for c in CONDITIONS)  # the readings: every set under every condition
LIBRARY = INPUTS / "clean" / "combined.parquet"
RUNS = runs_dir()  # build/evaluation_runs/ on main, build/evaluation_runs/branches/<branch>/ elsewhere (pipeline/paths.py)
CUT = 25
STRATA = ["structure_availability", "pubchem_only", "in_pubchem", "in_coconut", "in_chebi", "max_pmid_count", "mass_band", "exact_mass", "fold",
          "in_competition_train", "in_cleaned_reference", "in_massspecgym_any_split", "absent_train_reference_msg", "in_legacy_tier1", "in_legacy_tier2",
          "n_target_references", "n_target_references_surviving", "gnps_chemistry_group", "challenge_subgroups", "source_studies",
          "query_instrument_classes", "query_adducts_reported", "query_polarities", "query_failure", "n_pool_acquisitions"]


def stages(query: Path, out: Path, processes: int, log=print, index=INDEX_DIR, base: Path | None = None) -> dict:
    """The spectra step and the three stages before the ranking, as pipeline/run.py runs them. With `base` (an earlier
    run's directory of the same dataset and view) only the isomer stage runs, on that run's scores."""
    from pipeline.formula import stage as formula
    from pipeline.formula_rank import stage as formula_rank
    from pipeline.formula_to_isomer import stage as formula_to_isomer
    from pipeline.formula_to_isomer.index import KEYS_FILE
    from pipeline.spectra import stage as spectra_step
    INDEX_DIR = index  # noqa: N806 (the index this run reads)
    if (out / "formula_to_isomer" / "record.json").exists():
        stop_if_stale(out / "formula_to_isomer", isomer_differences(out, INDEX_DIR, base))
        log(f"{out}: the stages are there")
        return {}
    if base is not None:
        r = formula_to_isomer.run(base / "formula_rank", out / "formula_to_isomer", index=INDEX_DIR, log=log)  # the stage's default cut
        return {"formula_to_isomer": r["timing_s"]["total"], "reused": str(base)}
    cleaned = out / "spectra"
    r = {"spectra": spectra_step.run(query, cleaned, "raw", log=log)}
    r["formula"] = formula.run(cleaned, out / "formula", processes=processes, log=log)
    r["formula_rank"] = formula_rank.run(out / "formula", cleaned, out / "formula_rank", restrict_to=Path(INDEX_DIR) / KEYS_FILE, processes=processes, log=log)
    r["formula_to_isomer"] = formula_to_isomer.run(out / "formula_rank", out / "formula_to_isomer", index=INDEX_DIR, log=log)  # the stage's default cut
    return {k: v["timing_s"]["total"] for k, v in r.items()}


# ------------------------------------------------------------------------- an output already there: is it this run's?

def stop_if_stale(where: Path, differences: list[str]) -> None:
    """Stop when an output already there was made with other settings or inputs than this run would use."""
    if differences:
        raise SystemExit(f"{where} is there but was made with other settings or inputs than this run would use:\n  " + "\n  ".join(differences)
                         + "\nUse a new --out, or remove that directory to run it again.")


def differences(expected: dict, recorded: dict) -> list[str]:
    return [f"{k}: recorded {recorded.get(k)!r}, this run {v!r}" for k, v in expected.items() if recorded.get(k) != v]


def isomer_differences(out: Path, index, base: Path | None) -> list[str]:
    """The isomer stage's output under `out` against what this run would read: the index, the default cut and the
    formula scores (the scoring stage's commit and the spectra file it read)."""
    from pipeline.formula_to_isomer import posterior as post
    rec = json.loads((out / "formula_to_isomer" / "record.json").read_text())
    idx = json.loads((Path(index) / "record.json").read_text())
    scores = json.loads(((base or out) / "formula_rank" / "record.json").read_text())
    expected = {"index rows": idx["counts"]["rows"], "index formulas": idx["counts"]["formulas"], "index git_commit": idx["git_commit"],
                "cut": post.RULE, "most formulas": post.TOP_SHARE if post.RULE == "share" else None,
                "least share": float(post.MIN_SHARE) if post.RULE == "share" else None,
                "formula scores' git_commit": scores.get("git_commit"), "spectra sha256": scores["input"].get("spectra_sha256")}
    c = rec["config"]
    rule = c.get("rule", "top")
    recorded = {"index rows": rec["index"]["rows"], "index formulas": rec["index"]["formulas"], "index git_commit": rec["index"]["git_commit"],
                "cut": rule, "most formulas": c["top"] if rule == "share" else None, "least share": c.get("min_share"),
                "formula scores' git_commit": rec["input"].get("scores_git_commit"), "spectra sha256": rec["input"].get("spectra_sha256")}
    return differences(expected, recorded)


LETTERS = ("a", "lambda", "b", "c", "f", "l", "an")
GLACIER_KEYS = ("c", "top", "glacier_sha256", "adduct", "energy_ev", "instrument")


def stage_expected(out: Path, weights: str, hide, spectra: Path, reference, library: bool, analogue_hide=None, structures=None,
                   q: float | None = None, annotated_first: bool = False) -> dict:
    """What a ranking-stage run of this script would record, in the terms rank_recorded reads from a record (q None: the
    shipped share)."""
    from pipeline.formula_rank.stage import sha256
    from pipeline.isomer_rank import combiner, score
    from pipeline.isomer_rank import stage as isomer_rank
    from pipeline.spectra import resolve
    cfg = combiner.configure(weights, [], score.Q, log=lambda *a: None)  # a named set: its centring is its own
    cand = json.loads((out / "formula_to_isomer" / "record.json").read_text())
    e = {"contract": isomer_rank.CONTRACT, "set of weights": cfg.name, "q": score.Q if q is None else q, "annotated first": bool(annotated_first),
         "cutoff": score.CUTOFF, "keep": isomer_rank.KEEP,
         "weights": {k: cfg.info[k] for k in LETTERS if k in cfg.info},
         "GLACIER's term": None if cfg.glacier is None else {**cfg.glacier, "c": float(cfg.weights["glacier"]), "top": cfg.shortlist},
         "centring": cfg.centring, "pooling": cfg.ranker.get("pooling") if "cosine" in cfg.scorers else None,
         "ranker sha256": cfg.ranker.get("ranker_sha256") if "cosine" in cfg.scorers else None,
         "candidates' index": cand.get("index"), "candidates' git_commit": cand.get("git_commit"),
         "spectra sha256": sha256(resolve(spectra)),
         "reference files": json.loads((Path(reference) / "record.json").read_text())["files"] if library else None,
         "hide sha256": sha256(hide) if hide is not None else None}
    if "ana" in cfg.scorers:
        from pipeline.isomer_rank import analogue as A
        e["analogue search"] = {"reference": str(Path(reference).resolve()), "structures": str(Path(structures or A.STRUCTURES_FILE).resolve()),
                                "hide rows": pq.ParquetFile(analogue_hide).metadata.num_rows if analogue_hide is not None else None}
    if e["reference files"] is not None:
        e["reference files"] = {f: v["sha256"] for f, v in e["reference files"].items()}
    return e


def rank_recorded(rec: dict) -> dict:
    """A ranking-stage record in the terms of stage_expected."""
    from pipeline.isomer_rank.combiner import recorded_centring, recorded_pooling
    c, i = rec["config"], rec["input"]
    w, sim, ana = c.get("weights") or {}, c.get("simulated"), c.get("analogue")
    out = {"contract": rec.get("contract"), "set of weights": c.get("weights_set"), "q": c.get("q"), "annotated first": bool(c.get("annotated_first", False)),
           "cutoff": c.get("cutoff"), "keep": c.get("keep"),
           "weights": None if w.get("per_molecule") else {k: w[k] for k in LETTERS if k in w},
           "GLACIER's term": None if not sim else {k: sim.get(k) for k in GLACIER_KEYS},
           "centring": recorded_centring(rec), "pooling": recorded_pooling(rec),
           "ranker sha256": (i.get("ranker") or {}).get("sha256"), "candidates' index": i.get("index"), "candidates' git_commit": i.get("candidates_git_commit"),
           "spectra sha256": i.get("spectra_sha256"),
           "reference files": None if i.get("reference") is None else i["reference"].get("files_sha256"),
           "hide sha256": i["hide"].get("sha256") if isinstance(i.get("hide"), dict) else None}
    if c.get("analogue"):
        root = Path(__file__).resolve().parents[4]
        where = lambda x: None if x is None else str(Path(x).resolve() if Path(x).is_absolute() else (root / x).resolve())  # noqa: E731 (a relative path is the checkout's)
        out["analogue search"] = {"reference": where((ana or {}).get("reference")), "structures": where((ana or {}).get("structures")),
                                  "hide rows": ((ana or {}).get("hide") or {}).get("rows")}
    return out


def library_keys(library=LIBRARY) -> pd.DataFrame:
    """The cleaned library's (row ordinal, molecule_key, observation_key): what the manifests' library_row names."""
    t = pq.read_table(library, columns=["molecule_key", "observation_key"]).to_pandas()
    t["library_row"] = np.arange(len(t))
    return t


def hide_files(dataset: str, out: Path, lib: pd.DataFrame, cases: set, evaluation=None) -> dict:
    d = Path(catalog.entry(dataset, evaluation)["dir"] if evaluation else catalog.entry(dataset)["dir"])
    tw = pq.read_table(d / "manifests" / "acquisition_twins.parquet", columns=["case_id", "library_row"]).to_pandas().drop_duplicates()
    tw = tw[tw.case_id.isin(cases)].merge(lib[["library_row", "observation_key"]], on="library_row", how="left", validate="many_to_one")
    if tw.observation_key.isna().any():
        raise RuntimeError(f"{dataset}: a twin's library row is not in {LIBRARY}")
    ex = pq.read_table(d / "manifests" / "identity_exclusion.parquet", columns=["case_id", "key"]).to_pandas().drop_duplicates()
    nr = ex[ex.case_id.isin(cases)].merge(lib[["molecule_key", "observation_key"]], left_on="key", right_on="molecule_key", how="inner")
    nr = pd.concat([nr[["case_id", "observation_key"]], tw[["case_id", "observation_key"]]]).drop_duplicates()  # a twin filed under another key stays hidden too
    counts = {}
    for name, h in (("twins", tw), ("noref", nr)):
        t = pa.table({"molecule_id": h.case_id.to_numpy(str), "observation_key": h.observation_key.to_numpy(str)})
        pq.write_table(t, out / f"hide_{name}.parquet")
        counts[name] = {"rows": int(len(h)), "cases": int(h.case_id.nunique())}
    return counts


def rank(out: Path, name: str, weights: str, hide, processes: int, library: bool = True, log=print, spectra: Path | None = None, reference=REFERENCE_DIR,
         ranker=None, cosines=None, analogue_hide=None, structures=None, simulations=None, simulation_cache=None, glacier=None,
         q: float | None = None, annotated_first: bool = False, embedding_library=None) -> float:
    from pipeline.isomer_rank import combiner, score
    from pipeline.isomer_rank import stage as isomer_rank
    o = out / f"isomer_rank_{name}"
    cfg = combiner.configure(weights, [], score.Q, log=lambda *a: None)
    if (o / "record.json").exists():
        expected = stage_expected(out, weights, hide, spectra or out / "spectra", reference, library, analogue_hide, structures, q, annotated_first)
        stop_if_stale(o, differences(expected, rank_recorded(json.loads((o / "record.json").read_text()))))
        log(f"{o}: there, and its record is this run's")
        return 0.0
    t = time.time()
    kw = {} if ranker is None else {"ranker": ranker}
    if cosines is not None and "cosine" in cfg.scorers:
        kw["cosines"] = cosines
    if "ana" in cfg.scorers:
        kw.update({"analogue_reference": reference, "analogue_hide": analogue_hide, "structures": structures})
    if q is not None:
        kw["q"] = q
    if annotated_first:
        kw["annotated_first"] = True
    if embedding_library is not None and "emb" in cfg.scorers:
        kw["embedding_library"] = embedding_library
    isomer_rank.run(out / "formula_to_isomer", spectra or out / "spectra", o, reference=reference if library else None, hide=hide, weights=weights, log=log,
                    threads=processes, processes=processes, simulations=simulations, simulation_cache=simulation_cache, glacier=glacier, **kw)
    return round(time.time() - t, 1)


def set_caches(weights: str, caches: list):
    """The cosine caches of the set `weights` among `caches` (one per checkpoint, the shipped ranker set's first): the first
    for a set of one checkpoint; for a set of several, each checkpoint's own cache, found by the checkpoint's SHA-256 in the
    cache's record and given in the set's order (None, and the stage computes the cosines, when a checkpoint has no cache
    among them: the sets of several checkpoints do not all name the same ones)."""
    from pipeline.isomer_rank import combiner, score
    ranker = combiner.configure(weights, [], score.Q, log=lambda *a: None).ranker
    if not ranker.get("ranker_files"):
        return caches[0] if caches else None
    by_checkpoint = {json.loads((Path(c) / "record.json").read_text())["ranker"]["sha256"]: c for c in caches}
    picked = [by_checkpoint.get(h) for h in ranker["ranker_sha256s"]]
    return picked if all(c is not None for c in picked) else None


def ranked(out: Path, name: str) -> pd.DataFrame:
    return pq.read_table(out / f"isomer_rank_{name}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()


def treatment(q: float | None, annotated_first: bool) -> str | None:
    """The reading's suffix of a run at another class share than the shipped one (--q, --annotated-first): None at the
    shipped share; `share_0p15` at q 0.15; `annotated_first` for the limit (run at the shipped share, which does not move
    its order)."""
    from pipeline.isomer_rank import score
    if annotated_first:
        if q is not None and abs(q - score.Q) > 1e-12:
            raise SystemExit("--annotated-first orders by the class first: give no --q (the order inside each class does not depend on it)")
        return "annotated_first"
    if q is None or abs(q - score.Q) <= 1e-12:
        return None
    if not 0.0 < q < 1.0:
        raise SystemExit(f"--q {q}: strictly between 0 and 1 (for the limit of 0, --annotated-first)")
    return "share_" + f"{q:g}".replace(".", "p")


TREATED = "__"  # <set label>__<treatment>: a reading of a set at another class share


def treatments(out: Path) -> list[str]:
    """The treatment readings whose library-off run is in `out` (<set label>__<treatment>), sorted."""
    return sorted(p.name[len("isomer_rank_"):-len("_nolib")] for p in Path(out).glob(f"isomer_rank_*{TREATED}*_nolib") if (p / "record.json").exists())


OLD_NAMES = {"formula": "t0", "others": ("t1", "t3")}  # the names of a tree this script wrote before 14 November 2026 (tiers 0, 1 and 3)


def orders(out: Path, formula: str | None = None, others: tuple | None = None) -> dict:
    """{reading: {molecule_id: [keys in order]}}; a set other than formula-only under a library condition is
    formula-only's promoted candidates of that condition (in their order) followed by the set's library-off order
    without them. The readings' names: `formula` formula-only's and `others` the other sets' (default today's; a tree
    of the dated scripts takes OLD_NAMES)."""
    lists = lambda r: {m: g.key.tolist() for m, g in r.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)}  # noqa: E731
    f0 = label(FORMULA_ONLY) if formula is None else formula
    others = [t for i, t in enumerate([label(s) for s in SETS[1:]] if others is None else others)
              if i == 0 or (Path(out) / f"isomer_rank_{t}_nolib" / "record.json").exists()]  # the first is always read; a run before the others has none
    others += [t for t in treatments(out) if t not in others]  # the readings at another class share (--q, --annotated-first)
    o = {c: lists(ranked(out, c)) for c in (f"{f0}_nolib", f"{f0}_twins", f"{f0}_noref", *(f"{t}_nolib" for t in others))}
    for cond in ("twins", "noref"):
        r = ranked(out, f"{f0}_{cond}")
        promoted = lists(r[r.promoted])
        for t in others:
            o[f"{t}_{cond}"] = {}
            for m, ks in o[f"{t}_nolib"].items():
                first = promoted.get(m, [])
                seen = set(first)
                o[f"{t}_{cond}"][m] = first + [k for k in ks if k not in seen]
    return o


def per_molecule(dataset: str, out: Path, o: dict, spectra: Path | None = None, evaluation=None) -> pd.DataFrame:
    kw = {} if evaluation is None else {"root": evaluation}
    pop = catalog.population(dataset, **kw)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    accepted = catalog.answers(dataset, **kw).groupby("case_id").metric_key.agg(set).to_dict()
    c = pq.read_table(out / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "formula_rank", "key"]).to_pandas()
    pairs = pd.DataFrame([(m, k) for m, ks in accepted.items() for k in ks], columns=["molecule_id", "key"])
    c = c.merge(pairs, on=["molecule_id", "key"], how="inner")
    answer_formula_rank = c.groupby("molecule_id").formula_rank.min()
    mols = pq.read_table(out / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id", "status", "n_formulas", "n_scored", "n_candidates"]).to_pandas().set_index("molecule_id")
    spectra = pq.read_table((spectra or out / "spectra") / "spectra.parquet", columns=["molecule_id"]).to_pandas().molecule_id.value_counts()
    d = pd.DataFrame(index=pop.index)
    d["dataset"] = dataset
    d["n_spectra"] = spectra.reindex(d.index).fillna(0).astype(int)
    d = d.join(mols)
    d["found"] = d.index.isin(answer_formula_rank.index)
    d["answer_formula_rank"] = answer_formula_rank.reindex(d.index)
    for cfg in o:
        place = {}
        for m, keys in o[cfg].items():
            acc = accepted.get(m, ())
            place[m] = next((i + 1 for i, k in enumerate(keys) if k in acc), np.nan)
        d[f"place_{cfg}"] = pd.Series(place).reindex(d.index)
    return d.join(pop[[s for s in STRATA if s in pop.columns]])


def summary(d: pd.DataFrame) -> dict:
    out = {"molecules": int(len(d)), "with_a_spectrum": int((d.n_spectra > 0).sum()), "answer_among_candidates": round(float(d.found.mean()), 4),
           "answer_formula_first": round(float((d.answer_formula_rank == 1).mean()), 4)}
    for cfg in (c for c in CONFIGS if f"place_{c}" in d):
        p = d[f"place_{cfg}"]
        out[cfg] = {"mrr@25": round(float((1 / p.where(p <= CUT)).fillna(0).mean()), 4), **{f"hit@{k}": round(float((p <= k).mean()), 4) for k in (1, 5, 25)}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--view", default="up_to_3_spectra")
    ap.add_argument("--out", default=str(RUNS), help="the output tree (default %(default)s: this checkout's build/; on a branch other than main, under the branch's name)")
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--check-reconstruction", action="store_true", help="also run ranker-glacier with the twins hidden and compare with the assembled order")
    ap.add_argument("--reuse", default=None, help="an earlier run's output tree: read its spectra, scores and hide files; run the isomer stage and the ranking only")
    ap.add_argument("--evaluation", default=None, help="the evaluation build's root (default: the shared inputs' evaluation/, pipeline/paths.py)")
    ap.add_argument("--index", default=str(INDEX_DIR), help="the isomer index (default %(default)s)")
    ap.add_argument("--reference", default=str(REFERENCE_DIR), help="the reference spectra (default %(default)s)")
    ap.add_argument("--library", default=str(LIBRARY), help="the cleaned library, read for the hide files when they are not there (default %(default)s)")
    ap.add_argument("--ranker", default=None, help="the ranker's checkpoint (default: the ranking stage's)")
    ap.add_argument("--cosines", nargs="+", default=None, help="the ranker's cosine caches of the three-spectrum view's candidates, <dir>/<dataset>: one root per "
                    "checkpoint, the shipped ranker set's checkpoint first and the others in any order. A set of one checkpoint reads the first "
                    "root; a set of several (ranker_files) reads each checkpoint's own root, found by the checkpoint's SHA-256 in the cache's "
                    "record, and computes its cosines when a checkpoint has no root or a dataset's cache is missing")
    ap.add_argument("--structures", default=None, help="the analogue term: the library molecules' fingerprints (default pipeline/isomer_rank/analogue.py's)")
    ap.add_argument("--simulations", nargs="*", default=None, help="GLACIER's stores of simulations (default: this box's that exist)")
    ap.add_argument("--glacier", default=None, help="GLACIER's release checkpoint (default: the ranking stage's, build/glacier/glacier_msg.ckpt)")
    ap.add_argument("--q", type=float, default=None, help="a treatment: the default set at this PubChem-only class share as well (strictly between 0 and 1)")
    ap.add_argument("--annotated-first", action="store_true", help="a treatment: the default set with the annotated candidates first (the limit of a share of 0)")
    ap.add_argument("--treatment-set", default=None, help="a treatment: this shipped set of weights as well, library off, as the reading <label>__set")
    ap.add_argument("--treatment-cosines", nargs="+", default=None, help="the treatment set's cosine caches: one root per checkpoint, in the set's order (<root>/<dataset>)")
    ap.add_argument("--treatment-datasets", nargs="+", default=None, choices=DATASETS, help="the datasets the treatment set runs on (default: every one read)")
    ap.add_argument("--embedding-library", default=None, help="the embedding-analogue term's embeddings file, for a treatment set with e (default embedding_term.py's)")
    from pipeline.isomer_rank.stage import cache_args, cache_choice
    cache_args(ap)
    a = ap.parse_args()
    tag = treatment(a.q, a.annotated_first)
    if a.treatment_set is not None and (tag is not None or a.treatment_set == DEFAULT_SET or a.treatment_set not in W.COMBINER):
        raise SystemExit(f"--treatment-set {a.treatment_set!r}: a shipped set other than the default ({DEFAULT_SET}), and not with --q or --annotated-first")
    ev = {} if a.evaluation is None else {"root": a.evaluation}
    lib = None
    for dataset in a.datasets:
        out = Path(a.out) / dataset / a.view
        with lock(out):  # one run writes a dataset's directory at a time (pipeline/paths.py, lock)
            t0 = time.time()
            out.mkdir(parents=True, exist_ok=True)
            base = Path(a.reuse) / dataset / a.view if a.reuse else None
            if base is not None and not (base / "formula_rank" / "record.json").exists():
                raise SystemExit(f"{base} holds no scoring-stage output to reuse")
            spectra = base / "spectra" if base is not None else out / "spectra"
            query = catalog.query_path(dataset, a.view, conditional=dataset in CONDITIONAL, **ev)
            log = lambda s: print(f"[{dataset}] {s}", flush=True)  # noqa: E731
            timing = {"stages": stages(query, out, a.processes, log, index=a.index, base=base)}
            cases = set(pq.read_table(query, columns=["molecule_id"]).column("molecule_id").to_pylist())
            if not (out / "hide_noref.parquet").exists():
                if base is not None and (base / "hide_noref.parquet").exists():  # the hide files name library rows of the cases: the cut does not move them
                    for name in ("hide_twins.parquet", "hide_noref.parquet", "hide.json"):
                        shutil.copyfile(base / name, out / name)
                else:
                    lib = library_keys(a.library) if lib is None else lib
                    hidden = hide_files(dataset, out, lib, cases, a.evaluation)
                    (out / "hide.json").write_text(json.dumps(hidden, indent=1) + "\n")
            rk = {"log": log, "spectra": spectra, "reference": a.reference, "ranker": a.ranker, "simulations": a.simulations,
                  "simulation_cache": cache_choice(a), "glacier": a.glacier, "embedding_library": a.embedding_library}
            caches = []  # this dataset's caches, one per checkpoint, up to the first root that holds none for it
            for root in (a.cosines or []) if a.view == "up_to_3_spectra" else []:
                if not (Path(root) / dataset / "record.json").exists():
                    break
                caches.append(Path(root) / dataset)
            f0 = label(FORMULA_ONLY)
            timing[f"{f0}_nolib"] = rank(out, f"{f0}_nolib", FORMULA_ONLY, None, a.processes, library=False, **rk)
            timing[f"{f0}_twins"] = rank(out, f"{f0}_twins", FORMULA_ONLY, out / "hide_twins.parquet", a.processes, **rk)
            timing[f"{f0}_noref"] = rank(out, f"{f0}_noref", FORMULA_ONLY, out / "hide_noref.parquet", a.processes, **rk)
            for name in SETS[1:]:
                timing[f"{label(name)}_nolib"] = rank(out, f"{label(name)}_nolib", name, None, a.processes, library=False, cosines=set_caches(name, caches),
                                                      analogue_hide=out / "hide_noref.parquet", structures=a.structures, **rk)
            if tag is not None:
                name = f"{label(DEFAULT_SET)}{TREATED}{tag}_nolib"
                timing[name] = rank(out, name, DEFAULT_SET, None, a.processes, library=False, cosines=set_caches(DEFAULT_SET, caches), analogue_hide=out / "hide_noref.parquet",
                                    structures=a.structures, q=a.q, annotated_first=a.annotated_first, **rk)
            skipped_treatment = None
            if a.treatment_set is not None:
                if a.treatment_datasets is None or dataset in a.treatment_datasets:
                    name = f"{label(a.treatment_set)}{TREATED}set_nolib"
                    tc = None
                    if a.treatment_cosines and a.view == "up_to_3_spectra":
                        tc = [Path(r) / dataset for r in a.treatment_cosines]
                        tc = tc[0] if len(tc) == 1 else tc
                    timing[name] = rank(out, name, a.treatment_set, None, a.processes, library=False, cosines=tc, analogue_hide=out / "hide_noref.parquet",
                                        structures=a.structures, **rk)
                else:
                    skipped_treatment = a.treatment_set
            o = orders(out)
            check = None
            if a.check_reconstruction:
                run_name = f"{label(DEFAULT_SET)}_twins_run"
                timing[run_name] = rank(out, run_name, DEFAULT_SET, out / "hide_twins.parquet", a.processes, **rk)
                r = ranked(out, run_name).sort_values(["molecule_id", "rank"])
                real = {m: g.key.tolist()[:CUT] for m, g in r.groupby("molecule_id", sort=False)}
                check = {"molecules": len(real), "first_25_differ": int(sum(real[m] != o[f"{label(DEFAULT_SET)}_twins"][m][:CUT] for m in real))}
                log(f"reconstruction check: {check}")
            d = per_molecule(dataset, out, o, spectra, a.evaluation)
            d.to_parquet(out / "per_molecule.parquet")
            iso = json.loads((out / "formula_to_isomer" / "record.json").read_text())["config"]
            rec = {"dataset": dataset, "view": a.view, "query_file": str(query), "conditional_adducts": dataset in CONDITIONAL, "reused_from": None if base is None else str(base),
                   "isomer_cut": {k: iso.get(k) for k in ("rule", "top", "min_share")}, "summary": summary(d), "treatments": treatments(out),
                   **({"treatment_not_run_here": skipped_treatment} if skipped_treatment else {}),
                   "hide": json.loads((out / "hide.json").read_text()), "reconstruction_check": check, "seconds": timing, "total_s": round(time.time() - t0, 1)}
            (out / "reading.json").write_text(json.dumps(rec, indent=1) + "\n")
            log(json.dumps(rec["summary"]))


if __name__ == "__main__":
    main()
