"""Build the dataset "Answers at places 2 to 25" from the captures (README.md beside this file says what it holds).

  .venv/bin/python -I pipeline/evaluation/answers_at_places_2_to_25/build.py [--datasets D ...] [--processes N]
      [--captures DIR] [--training DIR] [--out DIR] [--record DIR | --no-record]

Reads each dataset's capture (capture.py: build/answers_at_places_2_to_25/capture/<dataset>/), the dataset's population,
answers, query file and solution (pipeline/evaluation/catalog.py), the cleaned spectra the capture's stage read, the
vendor table of the default set, and the fingerprints of the ranker's training molecules (closeness.py). A dataset
without a capture is left out and named in the record; `--datasets` builds from some of them only.

A molecule is a member when the best-placed accepted answer stands at places 2 to 25 among all its candidates in the
capture's order (the default set of weights, the three-spectrum view, the library off).

Writes build/answers_at_places_2_to_25/dataset/ in this checkout (molecules.parquet, candidates.parquet, spectra.parquet,
queries.parquet, answers.parquet, solution.csv, and record.json last), and the tracked record
pipeline/results/evaluation/answers_at_places_2_to_25/ (members.csv, summary.json). It stops, and writes nothing, when
a check fails.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import DATASETS, QUERY_COLUMNS, catalog, organizer_identity  # noqa: E402
from pipeline.evaluation.answers_at_places_2_to_25 import CAPTURES, CONDITIONAL, FIRST, ID, LAST, NAME, RECORD, ROOT, SET, TRAINING, VIEW, WORK  # noqa: E402
from pipeline.evaluation.answers_at_places_2_to_25 import closeness  # noqa: E402
from pipeline.evaluation.identity import load_protected  # noqa: E402
from pipeline.evaluation.provenance import git_state  # noqa: E402
from pipeline.paths import lock  # noqa: E402

# a molecule that is in two datasets is kept in both; `one_per_identity_group` marks the case of the first of these
PRECEDENCE = ["enveda_natural_products", "timsbench_plant_standards", "casmi2022_transfer", "casmi2017", "public_natural_products",
              "gnps_timstof_stress"]
POPULATION = ["component_id", "fold", "scaffold_fold", "scaffold_group_id", "formula", "exact_mass", "primary_answer_smiles", "pubchem_only",
              "structure_availability", "in_competition_train", "in_cleaned_reference", "in_massspecgym_any_split", "in_legacy_tier1",
              "in_legacy_tier2", "n_target_references", "n_target_references_surviving", "source_studies", "challenge_subgroups", "gnps_chemistry_group"]
FRAGMENT_BELOW = 1.5  # a fragment peak lies more than this many Da below the precursor (the scorers' own cut)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def spectra_summary(sp: pd.DataFrame) -> pd.DataFrame:
    """One row per molecule of its cleaned query spectra."""
    n_frag = [int((np.asarray(mz, float) < p - FRAGMENT_BELOW).sum()) for mz, p in zip(sp.ms2_mzs, sp.precursor_mz)]
    g = sp.assign(n_fragment_peaks=n_frag).groupby("molecule_id")
    join = lambda s: "|".join(sorted({str(x) for x in s if x is not None}))  # noqa: E731
    return pd.DataFrame({"n_spectra": g.size(), "adducts": g.adduct.agg(join), "ionization_modes": g.ionization_mode.agg(join),
                         "instrument_types": g.instrument_type.agg(join), "has_mh": g.adduct.agg(lambda s: "[M+H]+" in set(s)),
                         "precursor_mz_mean": g.precursor_mz.mean(), "fragment_peaks_mean": g.n_fragment_peaks.mean()})


def trained_on(pop: pd.DataFrame) -> pd.Series:
    """The ranker was trained on the molecule's measured spectra: it is in the cleaned table and in neither legacy dev
    tier (the readings' rule: pipeline/results/evaluation/scripts/pipeline_summary.py)."""
    return pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)


def one_dataset(ds: str, cap: Path, vendor_keys: set) -> dict:
    """The members of one dataset and their rows of every file."""
    rec = json.loads((cap / "capture.json").read_text())
    if rec["weights_set"] != SET or rec["library"] != "off":
        raise SystemExit(f"{cap}: not a capture of {SET} with the library off")
    cm = pd.read_parquet(cap / "molecules.parquet").set_index("molecule_id")
    pop = catalog.population(ds)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    if set(cm.index) - set(pop.index):
        raise SystemExit(f"{ds}: the capture holds molecules outside the dataset's primary denominator")
    place = cm.place.reindex(pop.index)
    census = {"enrolled": int(len(pop)), "no_candidates": int(place.isna().sum()), "answer_not_a_candidate": int((place == -1).sum()),
              "answer_at_place_1": int((place == 1).sum()), "answer_at_places_2_to_25": int(((place >= FIRST) & (place <= LAST)).sum()),
              "answer_beyond_place_25": int((place > LAST).sum())}
    ids = place.index[(place >= FIRST) & (place <= LAST)]
    status = np.select([place.isna(), place == -1, place == 1, place <= LAST], ["no candidates", "answer not a candidate", "place 1", f"places {FIRST} to {LAST}"],
                       f"beyond place {LAST}")
    cen = pd.DataFrame({"molecule_id": pop.index, "source_dataset": ds, "fold": pop.fold.astype(str).values, "trained_on": trained_on(pop).values,
                        "status": status, "place": place.where(place > 0).astype("Int64").values,
                        "answer_shortlisted": cm.answer_shortlisted.reindex(pop.index).fillna(False).astype(bool).values,
                        "member": place.between(FIRST, LAST).values})
    idset = pa.array(list(ids), pa.string())

    k = pq.read_table(cap / "candidates.parquet").to_pandas()
    k = k.rename(columns={"rank": "place"})  # the dataset's one word for it
    k = k[k.molecule_id.isin(set(ids))].sort_values(["molecule_id", "place"], kind="stable").reset_index(drop=True)
    k.insert(0, "source_dataset", ds)
    a = k[k.is_answer].drop_duplicates("molecule_id").set_index("molecule_id")  # the best-placed accepted answer
    k = k.join(a[["place", "formula_key"]].rename(columns={"place": "answer_place", "formula_key": "answer_formula_key"}), on="molecule_id")
    k["same_formula_as_answer"] = k.formula_key.values == k.answer_formula_key.values
    k["ahead_of_answer"] = k.place.values < k.answer_place.values
    k["literature"] = np.log1p(k.pmid_count.values) + np.log1p(k.patent_count.values)
    k["np_flag"] = k.in_coconut.values | k.in_taxonomy.values
    k["vendor"] = k.annotated.values & k.key.isin(vendor_keys).values
    k = k.drop(columns=["answer_place", "answer_formula_key"])

    m = pop.loc[ids, [c for c in POPULATION if c in pop.columns]].rename(columns={"component_id": "identity_group"})
    m.insert(0, "source_dataset", ds)
    m.insert(3, "trained_on", trained_on(m))
    m["place"] = a.place.reindex(ids).astype(np.int64)
    m["reciprocal_rank"] = 1.0 / m.place
    for col, name in (("key", "answer_key"), ("smiles", "answer_smiles"), ("shortlisted", "answer_shortlisted"), ("annotated", "answer_annotated"),
                      ("formula_rank", "answer_formula_rank"), ("pmid_count", "answer_pmid_count"), ("patent_count", "answer_patent_count"),
                      ("np_flag", "answer_np_flag"), ("vendor", "answer_vendor"), ("np_value", "answer_np_value"), ("score", "answer_score")):
        m[name] = k[k.is_answer].drop_duplicates("molecule_id").set_index("molecule_id")[col].reindex(ids)
    m = m.join(cm[["n_candidates", "n_formulas", "n_annotated", "n_shortlisted", "n_same_formula", "n_same_formula_annotated", "cosine_place",
                   "cosine_place_same_formula"]])
    ahead = k[k.ahead_of_answer].groupby("molecule_id")
    m["n_ahead"] = ahead.size().reindex(ids).fillna(0).astype(np.int64)
    m["n_ahead_same_formula"] = ahead.same_formula_as_answer.sum().reindex(ids).fillna(0).astype(np.int64)
    m["n_ahead_annotated"] = ahead.annotated.sum().reindex(ids).fillna(0).astype(np.int64)
    f = k[k.place == 1].set_index("molecule_id")
    m["first_key"], m["first_smiles"] = f.key.reindex(ids), f.smiles.reindex(ids)
    m["first_same_formula"], m["first_annotated"] = f.same_formula_as_answer.reindex(ids), f.annotated.reindex(ids)
    m["first_score_minus_answer"] = f.score.reindex(ids) - m.answer_score

    sp = pq.read_table(rec["inputs"]["spectra"])
    sp = sp.filter(pc.is_in(sp.column("molecule_id"), value_set=idset.cast(sp.schema.field("molecule_id").type))).to_pandas()
    m = m.join(spectra_summary(sp))
    sp.insert(0, "source_dataset", ds)

    qfile = catalog.query_path(ds, VIEW, conditional=ds in CONDITIONAL)
    q = pq.read_table(qfile, columns=QUERY_COLUMNS)
    q = q.filter(pc.is_in(q.column("molecule_id"), value_set=idset.cast(q.schema.field("molecule_id").type)))
    ans = catalog.answers(ds)
    ans = ans[ans.case_id.isin(set(ids))].rename(columns={"case_id": "molecule_id", "dataset_id": "source_dataset"})
    with open(catalog.solution_path(ds), newline="") as fh:
        solution = [r for r in csv.DictReader(fh) if r["molecule_id"] in set(ids)]
    return {"census": census, "all_molecules": cen, "molecules": m.reset_index(names="molecule_id"), "candidates": k, "spectra": sp, "queries": q, "answers": ans,
            "solution": solution, "capture": {"directory": str(cap), **{x: rec[x] for x in ("inputs", "check_against_the_saved_run", "checkpoints",
                                                                                             "weights", "lambda", "counts")}},
            "query_file": str(qfile)}


def add_similarities(m: pd.DataFrame, k: pd.DataFrame, accepted: dict, training: Path, processes: int, log) -> None:
    """In place: each candidate's Tanimoto similarity to its molecule's answer; whether each candidate, and each answer,
    is one of the ranker's training molecules; each answer's nearest training molecule."""
    code, smiles = pd.factorize(k.smiles)
    fp, _, ok = closeness.fingerprints(list(smiles), processes)
    row = pd.Series(np.arange(len(k)), index=pd.MultiIndex.from_arrays([k.molecule_id, k.key]))
    arow = row.loc[list(zip(m.molecule_id, m.answer_key))].values  # the answer's row of the candidates
    of = pd.Series(arow, index=m.molecule_id.values).loc[k.molecule_id.values].values  # each candidate's answer row
    t = closeness.tanimoto(fp[code], fp[code[of]])
    k["tanimoto_to_answer"] = np.where(ok[code] & ok[code[of]], t, np.nan)
    m["first_tanimoto_to_answer"] = k.set_index(["molecule_id", "key"]).tanimoto_to_answer.loc[list(zip(m.molecule_id, m.first_key))].values
    log(f"similarity to the answer: {len(smiles):,} structures")
    q = fp[code[arow]]
    for name in closeness.LISTS:
        keys = closeness.keys(name, training).molecule_key
        at = pd.Series(np.arange(len(keys)), index=keys.values)
        k[f"trained_{name}"] = k.key.isin(at.index).values
        own = [at.reindex(sorted(accepted[i])).dropna().astype(np.int64).values for i in m.molecule_id]
        m[f"answer_trained_{name}"] = [len(o) > 0 for o in own]
        best, arg = closeness.nearest(q, name, processes=processes, directory=training)
        m[f"nearest_{name}"] = best
        m[f"nearest_{name}_key"] = np.where(arg >= 0, keys.values[np.maximum(arg, 0)], None)
        other = best.copy()
        again = np.flatnonzero(m[f"answer_trained_{name}"].values)
        if len(again):
            other[again] = closeness.nearest(q[again], name, masked=[own[i] for i in again], processes=processes, directory=training)[0]
        m[f"nearest_other_{name}"] = other
        log(f"nearest {name} training molecule: {len(m):,} answers, {len(again):,} of them in the list")


def organiser_check(m: pd.DataFrame, k: pd.DataFrame, solution: list) -> dict:
    """Each molecule's first 25 candidates, in the capture's order, scored with the pinned organiser metric against the
    solution: per source dataset, the metric's MRR@25 beside the mean of 1/place."""
    first = k[k.place <= LAST].sort_values(["molecule_id", "place"], kind="stable")
    sub = first.groupby("molecule_id", sort=False).smiles.agg(";".join).reset_index()
    sol = pd.DataFrame(solution)
    out = {}
    for ds, g in m.groupby("source_dataset", sort=False):
        ids = set(g.molecule_id)
        got = float(organizer_identity.score(sol[sol.molecule_id.isin(ids)].reset_index(drop=True), sub[sub.molecule_id.isin(ids)].reset_index(drop=True),
                                             "molecule_id"))
        out[ds] = {"organiser_metric": got, "mean_reciprocal_place": float(g.reciprocal_rank.mean())}
    return out


def checks(m: pd.DataFrame, k: pd.DataFrame, q: pa.Table, sp: pd.DataFrame, solution: list, protected: set) -> dict:
    ids = set(m.molecule_id)
    g = k.groupby("molecule_id")
    upto = k[k.place <= k.molecule_id.map(m.set_index("molecule_id").place)]
    c = {"molecule ids are unique": bool(m.molecule_id.is_unique),
         "every place is from 2 to 25": bool(m.place.between(FIRST, LAST).all()),
         "one row per candidate key": bool(not k.duplicated(["molecule_id", "key"]).any()),
         "every candidate up to the answer's place is kept": bool((upto.groupby("molecule_id").size().reindex(m.molecule_id).values == m.place.values).all()),
         "the answer's row stands at the recorded place": bool((g.apply(lambda d: d.loc[d.is_answer, "place"].min(), include_groups=False)
                                                                 .reindex(m.molecule_id).values == m.place.values).all()),
         "every molecule has a query spectrum": set(q.column("molecule_id").to_pylist()) == ids,
         "every molecule has a cleaned spectrum": set(sp.molecule_id) == ids,
         "the cleaned spectra are the query file's": set(sp.spectrum_id) <= set(q.column("spectrum_id").to_pylist()),
         "the query file has the competition's columns only": q.schema.names == QUERY_COLUMNS,
         "every molecule has a solution row": {r["molecule_id"] for r in solution} == ids and len(solution) == len(ids),
         "no accepted answer is a held-out identity": not (set(k.key[k.is_answer]) & protected)}
    return c


LABELS = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
          "public_natural_products": "Public natural products", "casmi2022_transfer": "CASMI 2022 transfer", "gnps_timstof_stress": "GNPS timsTOF stress",
          "casmi2017": "CASMI 2017"}


def counts_page(s: dict) -> str:
    """The record's page of counts, written from the summary."""
    have, mem = s["source_datasets"], s["members"]
    total = lambda d: sum(d[x] for x in have)  # noqa: E731
    lines = [f"# {s['name']}: the counts of the build", "",
             "Written by `pipeline/evaluation/answers_at_places_2_to_25/build.py`; do not edit it by hand. "
             "[The dataset's page](../../../evaluation/answers_at_places_2_to_25/README.md) says what the dataset is.", "",
             f"- **Built:** {s['built_utc']}, from commit `{(s['git']['commit'] or '')[:8]}`.",
             f"- **The rule:** {s['rule']}.",
             f"- **Members:** {mem['molecules']:,} molecules, {mem['identity_groups']:,} distinct identity groups.",
             *([f"- **Source datasets without a capture, left out:** {', '.join(LABELS[d] for d in s['datasets_without_a_capture'])}."]
               if s["datasets_without_a_capture"] else []), "",
             "## Where the answer stands, per source dataset", "",
             "Every enrolled molecule of each source dataset, by the place of its answer. Only the column \"places 2 to 25\" is in the dataset.", "",
             "| Source dataset | Enrolled | Place 1 | Places 2 to 25 | Beyond place 25 | Answer not a candidate | No candidates |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    keys = ("enrolled", "answer_at_place_1", "answer_at_places_2_to_25", "answer_beyond_place_25", "answer_not_a_candidate", "no_candidates")
    for d in have:
        c = s["census"][d]
        lines.append(f"| {LABELS[d]} | " + " | ".join(f"**{c[x]:,}**" if x == "answer_at_places_2_to_25" else f"{c[x]:,}" for x in keys) + " |")
    lines.append("| All | " + " | ".join(f"{sum(s['census'][d][x] for d in have):,}" for x in keys) + " |")
    rows = (("Molecules", "by_source_dataset"), ("In folds 0 to 4", "folds_0_to_4"), ("In the external-check fold", "external_check"),
            ("The ranker was trained on the molecule", "ranker_trained_on"), ("The ranker never saw the molecule", "ranker_never_saw"),
            ("The answer is an annotated candidate", "answer_annotated"), ("The query has an [M+H]+ spectrum", "has_mh"),
            ("The first candidate has the answer's formula", "first_candidate_of_the_answers_formula"),
            ("The answer is at places 2 to 5", "place_2_to_5"), ("The answer is at places 6 to 25", "place_6_to_25"))
    lines += ["", "## The members", "", "| | " + " | ".join(LABELS[d] for d in have) + " | All |", "|---|" + "---:|" * (len(have) + 1)]
    for label, key in rows:
        lines.append(f"| {label} | " + " | ".join(f"{mem[key][d]:,}" for d in have) + f" | {total(mem[key]):,} |")
    lines += ["", "## The checks", "", *[f"- {'passed' if ok else 'FAILED'}: {name}" for name, ok in s["checks"].items()], ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=None, choices=DATASETS, help="default: every dataset with a capture")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--captures", default=str(CAPTURES))
    ap.add_argument("--training", default=str(TRAINING), help="the fingerprints of the ranker's training molecules (closeness.py)")
    ap.add_argument("--out", default=str(WORK / "dataset"))
    ap.add_argument("--record", default=str(RECORD), help="the tracked record's directory")
    ap.add_argument("--no-record", action="store_true", help="write no tracked record (a trial build)")
    ap.add_argument("--frozen", default=str(ROOT / "legacy-pipeline" / "benchmark" / "frozen"), help="the held-out identities, for the check")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    caps = Path(a.captures)
    wanted = a.datasets or DATASETS
    have = [d for d in PRECEDENCE if d in wanted and (caps / d / "capture.json").exists()]
    left_out = [d for d in DATASETS if d not in have]
    if not have:
        raise SystemExit(f"no capture under {caps}: run capture.py first")
    from pipeline.isomer_rank import annotation_kind
    parts = {}
    for ds in have:
        table = json.loads((caps / ds / "capture.json").read_text())["inputs"]["obtainable"]
        vendor = set(pq.read_table(table or annotation_kind.default_table(), columns=["key"]).column("key").to_pylist())
        parts[ds] = one_dataset(ds, caps / ds, vendor)
        log(f"{ds}: {parts[ds]['census']}")
    m = pd.concat([parts[d]["molecules"] for d in have], ignore_index=True)
    k = pd.concat([parts[d]["candidates"] for d in have], ignore_index=True)
    sp = pd.concat([parts[d]["spectra"] for d in have], ignore_index=True)
    ans = pd.concat([parts[d]["answers"] for d in have], ignore_index=True)
    cen = pd.concat([parts[d]["all_molecules"] for d in have], ignore_index=True)
    q = pa.concat_tables([parts[d]["queries"].cast(parts[have[0]]["queries"].schema) for d in have])
    solution = [r for d in have for r in parts[d]["solution"]]
    m.insert(3, "one_per_identity_group", ~m.identity_group.duplicated())  # the datasets are in PRECEDENCE's order
    accepted = ans.groupby("molecule_id").metric_key.agg(set).to_dict()
    add_similarities(m, k, accepted, Path(a.training), a.processes, log)

    done = checks(m, k, q, sp, solution, set(load_protected(Path(a.frozen))["keys"]))
    metric = organiser_check(m, k, solution)
    done["the organiser metric gives the mean of 1/place on every source dataset"] = all(
        abs(v["organiser_metric"] - v["mean_reciprocal_place"]) < 1e-9 for v in metric.values())
    for name, ok in done.items():
        log(f"  {'ok    ' if ok else 'FAILED'} {name}")
    if not all(done.values()):
        log(f"  the organiser metric per source dataset: {metric}")
        raise SystemExit("a check failed: nothing written")

    out = Path(a.out)
    with lock(out):
        out.mkdir(parents=True, exist_ok=True)
        (out / "record.json").unlink(missing_ok=True)  # the record is written last: a directory without it is not a finished build
        m.to_parquet(out / "molecules.parquet", index=False)
        k.to_parquet(out / "candidates.parquet", index=False)
        sp.to_parquet(out / "spectra.parquet", index=False)
        ans.to_parquet(out / "answers.parquet", index=False)
        cen.to_parquet(out / "all_molecules.parquet", index=False)
        pq.write_table(q, out / "queries.parquet")
        with open(out / "solution.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["molecule_id", "smiles"])
            w.writeheader()
            w.writerows(solution)
        dev = m.fold.astype(str).isin(list("01234"))
        by = lambda mask: {d: int((mask & (m.source_dataset == d)).sum()) for d in have}  # noqa: E731
        summary = {
            "dataset": ID, "name": NAME,
            "rule": f"the best-placed accepted answer stands at places {FIRST} to {LAST} among all the molecule's candidates, in the order of the "
                    f"ranking stage with the set of weights {SET}, the view {VIEW} and the library off",
            "weights_set": SET, "view": VIEW, "library": "off", "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_datasets": have, "datasets_without_a_capture": left_out,
            "census": {d: parts[d]["census"] for d in have},
            "members": {"molecules": int(len(m)), "identity_groups": int(m.identity_group.nunique()), "by_source_dataset": by(pd.Series(True, index=m.index)),
                        "folds_0_to_4": by(dev), "external_check": by(~dev), "ranker_trained_on": by(m.trained_on), "ranker_never_saw": by(~m.trained_on),
                        "answer_annotated": by(m.answer_annotated.astype(bool)), "has_mh": by(m.has_mh.astype(bool)),
                        "first_candidate_of_the_answers_formula": by(m.first_same_formula.astype(bool)),
                        "place_2_to_5": by(m.place <= 5), "place_6_to_25": by(m.place > 5)},
            "rows": {"candidates": int(len(k)), "cleaned_spectra": int(len(sp)), "query_spectra": int(q.num_rows), "answers": int(len(ans))},
            "checks": done, "organiser_metric": metric,
            "captures": {d: parts[d]["capture"] for d in have}, "query_files": {d: parts[d]["query_file"] for d in have},
            "training_molecules": str(a.training), "git": git_state(ROOT), "seconds": round(time.time() - t0, 1)}
        files = ["molecules.parquet", "candidates.parquet", "spectra.parquet", "queries.parquet", "answers.parquet", "solution.csv", "all_molecules.parquet"]
        (out / "record.json").write_text(json.dumps({**summary, "files": {f: sha256(out / f) for f in files}}, indent=1) + "\n")
    log(f"wrote {out}: {len(m):,} molecules ({summary['members']['by_source_dataset']}), {len(k):,} candidates, {q.num_rows:,} query spectra; "
        f"{time.time() - t0:.0f} s")
    if not a.no_record:
        rdir = Path(a.record)
        rdir.mkdir(parents=True, exist_ok=True)
        cols = ["molecule_id", "source_dataset", "identity_group", "one_per_identity_group", "fold", "trained_on", "place", "answer_key", "first_key"]
        m[cols].to_csv(rdir / "members.csv", index=False, lineterminator="\n")
        (rdir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        (rdir / "counts.md").write_text(counts_page(summary))
        log(f"wrote the record {rdir}")


if __name__ == "__main__":
    main()
