"""A lower class share for PubChem-only candidates: the readings the registration fixed before any of them was made
(pipeline/docs/pubchem-only-share.md, 17 November 2026), the forecast and the submission rule it set, the probe table
of "annotated first", and the local dry runs of the Kaggle path.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/pubchem_only_share.py development [--tree TREE]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/pubchem_only_share.py external [--tree TREE]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/pubchem_only_share.py dry-run --before DIR --after DIR --treatment DIR --spectra FILE [--also DIR]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/pubchem_only_share.py page

The base is the default set, ranker-glacier-fragments-analogues, at the shipped share (one third); the three
treatments (TREATMENTS) are the same set at the share 0.15, at 0.05, and with every annotated candidate of a molecule
before every PubChem-only one ("annotated first", the limit of a share of 0: stage.py --annotated-first). TREE is the
branch's tree of pipeline_readings.py (default build/evaluation_runs/branches/pubchem-only-share/ of this checkout):
the base's readings are its `ranker_glacier_fragments_analogues_*`, a treatment's `ranker_glacier_fragments_analogues__<tag>_*`
(pipeline_readings.py --q Q or --annotated-first). Every run read is checked first (check_run: the set, the share, the
class order, the library off, the tree's candidates).

The reading is board-like MRR@25: the place of the first accepted answer under the library rule with the query's own
twins hidden (pipeline_readings.py assembles it from formula-only's promoted candidates and the run's library-off order),
its reciprocal up to 25, 0 beyond and for an answer only the spectral libraries hold (unreachable). Each treatment is
set against the base, paired by molecule (evaluation_refit.paired: 2,000 bootstrap resamples, seed 0).

development  the development folds (0 to 4) of the four development datasets: per dataset every molecule, and on
             Public natural products and GNPS timsTOF stress the molecules the ranker never saw; each split by the
             answer's class (annotated, PubChem-only) with the counts; and the checks (CHECKS). Writes the record and
             the page. Reads no molecule of the external check.
external     once, after `development`: CASMI 2022 transfer's key row (never seen, reachable, no reference spectrum left,
             annotated answer: 172 molecules), the PubChem-only answers of the same stratum (201), every molecule of
             CASMI 2022 transfer, and CASMI 2017 (every molecule, by class); the checks; then at once the forecasts,
             the submission rule and the probe table of "annotated first" (FORECAST, RULE, PROBE), written before
             anything else. The record marks the read as started before any answer is read; a second read, or a read
             once started, is refused.
dry-run      the local dry runs of the Kaggle path on the public test file: the default path's submission.csv before the
             change (--before) and after it (--after) byte for byte, and the proposed treatment's (--treatment), or
             "annotated first" when none is proposed, passing submission.check; with --also, another run of the same treatment
             (the notebook's path from code.zip, say) and whether its submission.csv is the same byte for byte. Reads no
             answer (the test file has none).
page         the page again from the record.

Writes pipeline/results/isomer_rank/pubchem_only_share.json (the record) and pubchem_only_share.md (the page).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import RESULTS  # noqa: E402
from pipeline.results.isomer_rank.scripts.evaluation_refit import paired  # noqa: E402

TREE = ROOT / "build" / "evaluation_runs" / "branches" / "pubchem-only-share"
VIEW = "up_to_3_spectra"
SET = "ranker-glacier-fragments-analogues"  # the base: the default set (weights.DEFAULT) since 17 November 2026
BASE = "ranker_glacier_fragments_analogues"  # its readings' name (pipeline_readings.label)
SHIPPED_Q = 1.0 / 3.0
TREATMENTS = {  # tag: (name, the share, annotated first)
    "share_0p15": ("the share 0.15", 0.15, False),
    "share_0p05": ("the share 0.05", 0.05, False),
    "annotated_first": ("annotated first", SHIPPED_Q, True),
}
DEVELOPMENT = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NEVER_SEEN_READ = ("public_natural_products", "gnps_timstof_stress")  # the ranker was trained on most of their molecules
EXTERNAL = ("casmi2022_transfer", "casmi2017")
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}
CLASSES = {"every": "every answer", "annotated": "annotated answers", "pubchem_only": "PubChem-only answers"}
READING = ROOT / "pipeline" / "results" / "evaluation" / "readings" / "pubchem-only-share" / "per_molecule.csv"  # the branch's reading of the base
RECORD, PAGE = RESULTS / "pubchem_only_share.json", RESULTS / "pubchem_only_share.md"
REGISTRATION = "pipeline/docs/pubchem-only-share.md"
BOARD, FACTOR, RANGE, NOISE = 0.409, 0.57, (0.26, 0.35), 0.03  # the base's public score; the factors of the forecast; the board's noise
PROBE_SHARES = (0.0, 0.1, 0.2, 0.3)
FORECAST = (f"the board forecast of a treatment is {BOARD} (the base's public score) plus a factor times its paired gain on CASMI 2022 transfer's key row: "
            f"at {FACTOR} (the six earlier board moves without new GLACIER simulations), and the range at {RANGE[0]} to {RANGE[1]} (what the board moved for the "
            "last two submissions, the base among them)")
RULE = (f"at most one treatment is proposed for submission: the one with the highest forecast at {FACTOR}, and only if {FACTOR} times its gain on the key row "
        f"is at least {NOISE} and the key row's paired interval lies above 0; on a tie the larger share (0.15, then 0.05, then annotated first); otherwise none")
PROBE = ("board(s) = 0.409 + k ((1 - s) X - s Y): X the paired gain of annotated first on the key row's annotated answers, Y the paired loss on the "
         "same stratum's PubChem-only answers, s the share of PubChem-only answers in the hidden test, k the board's factor")
CHECKS = ("the base's places equal the branch's reading molecule by molecule; at each treatment no annotated answer ranks lower within its molecule (the "
          "library-off order) than at the base except through a changed shortlist, each such molecule explained; the counts by class add up")


def log(m: str) -> None:
    print(m, flush=True)


# ------------------------------------------------------------------------------------------------------- the runs

def reading_name(tag: str | None) -> str:
    return BASE if tag is None else f"{BASE}__{tag}"


def check_run(tree: Path, ds: str, tag: str | None) -> dict:
    """The run behind a reading, checked: the set, the share and the class order the reading names, the library off,
    the candidates of the tree. Returns what the record keeps of it."""
    d = tree / ds / VIEW
    run = d / f"isomer_rank_{reading_name(tag)}_nolib"
    if not (run / "record.json").exists():
        raise SystemExit(f"{run} holds no complete run: run pipeline_readings.py " + ("" if tag is None else "with the treatment ") + f"for {ds} first")
    rec = json.loads((run / "record.json").read_text())
    c = rec["config"]
    q, first = (SHIPPED_Q, False) if tag is None else TREATMENTS[tag][1:]
    wrong = [what for what, bad in (
        ("the set of weights", c.get("weights_set") != SET), ("the share", abs(float(c.get("q")) - q) > 1e-12),
        ("the class order", bool(c.get("annotated_first", False)) != first), ("the library", rec["input"].get("reference") is not None),
        ("the candidates", Path(rec["input"]["candidates"]).resolve() != (d / "formula_to_isomer").resolve()),
        ("the centring", (c.get("configuration") or {}).get("centring") != "equal")) if bad]
    if wrong:
        raise SystemExit(f"{run}: not the run this reading names ({', '.join(wrong)})")
    return {"run": str(run), "q": c["q"], "annotated_first": bool(c.get("annotated_first", False)), "git_commit": rec.get("git_commit"),
            "glacier_structures": (c.get("simulated") or {}).get("structures"), "simulated_here": ((c.get("simulated") or {}).get("simulation") or {}).get("simulated_here")}


def molecules(tree: Path, ds: str) -> pd.DataFrame:
    """pipeline_readings.py's per-molecule table of a dataset, with the strata of pipeline_summary.py and the board-like
    reciprocal rank of the base and of each treatment run (b_<reading>)."""
    d = pd.read_parquet(tree / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    for tag in (None, *TREATMENTS):
        col = f"place_{reading_name(tag)}_twins"
        if col not in d:
            continue
        p = d[col]
        d[f"b_{reading_name(tag)}"] = (1 / p.where(p <= 25)).fillna(0.0).where(d.reachable, 0.0)
    return d


def compare(d: pd.DataFrame, sel: np.ndarray, tags) -> dict:
    """Every treatment against the base over the molecules `sel`, every answer and by class: the paired difference
    and the counts."""
    out = {"molecules": int(sel.sum()), "by_class_count": {k: int((sel & (d.klass == k).to_numpy()).sum()) for k in ("annotated", "pubchem_only", "unknown")}}
    if "stage_class" in d:
        sc = d.stage_class.to_numpy(object)
        out["the_stage_s_class"] = {"annotated_answers_it_scores_pubchem_only": int((sel & (d.klass == "annotated").to_numpy() & (sc == "pubchem_only")).sum()),
                                    "pubchem_only_answers_it_scores_annotated": int((sel & (d.klass == "pubchem_only").to_numpy() & (sc == "annotated")).sum()),
                                    "answers_not_among_the_candidates": int((sel & pd.isna(d.stage_class).to_numpy()).sum())}
    base = d[f"b_{BASE}"].to_numpy()
    for k in CLASSES:
        s = sel if k == "every" else sel & (d.klass == k).to_numpy()
        out[k] = {tag: paired(base[s], d[f"b_{reading_name(tag)}"].to_numpy()[s]) for tag in tags}
    return out


# ------------------------------------------------------------------------------------------------------- the checks

def same_as_reading(d: pd.DataFrame, ds: str) -> dict:
    """The base's places in the tree against the branch's committed reading (per_molecule.csv), molecule by molecule."""
    r = pd.read_csv(READING, low_memory=False)
    r = r[(r.dataset == ds) & (r["view"] == VIEW)].set_index("case_id")
    cols = [f"place_{BASE}_{c}" for c in ("nolib", "twins", "noref")]
    a, b = d[cols].reindex(r.index), r[cols]
    differ = int((~((a == b) | (a.isna() & b.isna()))).any(axis=1).sum())
    return {"molecules": int(len(r)), "same_molecules": bool(set(r.index) == set(d.index)), "places_that_differ": differ}


def ranked(run: Path) -> pd.DataFrame:
    return pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "score", "prior", "fragment", "analogue", "simulated"]).to_pandas()


def annotated_lower(tree: Path, ds: str, d: pd.DataFrame, tag: str, accepted: dict, key_class: dict) -> dict:
    """The molecules with an annotated answer (the readings' class) that ranks lower (the library-off place within the
    100 kept; beyond them counts as 101) at the treatment than at the base, and why. First the stage's class of the
    answer (stage_classes): an answer the stage scores PubChem-only falls by design, the share acting on it. For an
    answer the stage scores annotated, no change of shortlist cannot make it fall (the annotated class gains the same
    constant for every candidate of it, the PubChem-only class loses one), so each is put down to the shortlist: a
    candidate that overtook the answer and whose GLACIER, fragment or analogue term changed (newly shortlisted, or its
    formula's shortlisted candidates changed), or the answer's own fragment or analogue term falling."""
    base_p = d[f"place_{BASE}_nolib"].fillna(101)
    new_p = d[f"place_{reading_name(tag)}_nolib"].fillna(101)
    lower = d.index[(d.klass == "annotated") & (new_p > base_p)]
    out = {"molecules_with_an_annotated_answer": int((d.klass == "annotated").sum()), "lower": int(len(lower)), "stage_scores_it_pubchem_only": 0,
           "explained": 0, "unexplained": [], "kinds": {}}
    if not len(lower):
        return out
    rb = ranked(tree / ds / VIEW / f"isomer_rank_{BASE}_nolib")
    rt = ranked(tree / ds / VIEW / f"isomer_rank_{reading_name(tag)}_nolib")
    rb, rt = rb[rb.molecule_id.isin(lower)], rt[rt.molecule_id.isin(lower)]
    terms = lambda r: r.set_index("key")[["fragment", "analogue", "simulated"]].fillna(0.0)  # noqa: E731 (a row beyond the shortlist: no term)
    for m in lower:
        b, t = rb[rb.molecule_id == m], rt[rt.molecule_id == m]
        acc = accepted.get(m, set())
        ans_b, ans_t = b[b.key.isin(acc)].sort_values("rank"), t[t.key.isin(acc)].sort_values("rank")
        place_b = int(ans_b["rank"].iloc[0])  # in the base's 100: it ranks lower at the treatment
        if not key_class.get((m, ans_b.key.iloc[0]), True):
            out["stage_scores_it_pubchem_only"] += 1
            continue
        kinds = []
        if len(ans_t):
            place_t = int(ans_t["rank"].iloc[0])
            tb, tt = terms(ans_b.iloc[:1]).iloc[0], terms(ans_t.iloc[:1]).iloc[0]
            if (tt - tb).min() < -1e-9:
                kinds.append("the answer's own shortlist term fell")
        else:
            place_t = 101
            kinds.append("the answer left the 100 kept")
        tb_all, rank_b = terms(b), b.set_index("key")["rank"]
        for k, row in t[t["rank"] < place_t].set_index("key").iterrows():
            if k in rank_b.index and rank_b.loc[k] < place_b:
                continue  # above the answer at the base too
            now = row[["fragment", "analogue", "simulated"]].fillna(0.0)
            changed = (now - tb_all.loc[k]).abs().max() > 1e-9 if k in tb_all.index else (now.abs().sum() > 0 or pd.notna(row.simulated))
            if changed:
                kinds.append("a candidate whose shortlist terms changed overtook it")
                break
        if [x for x in kinds if x != "the answer left the 100 kept"]:
            out["explained"] += 1
            for k in kinds:
                out["kinds"][k] = out["kinds"].get(k, 0) + 1
        else:
            out["unexplained"].append(str(m))
    return out


def stage_classes(tree: Path, ds: str, accepted: dict) -> tuple[pd.Series, dict]:
    """The ranking stage's class of each molecule's answer, which the share acts on (score.annotated: any of
    score.ANNOTATION_FLAGS on the candidate's own key), where the readings' class is the evaluation build's
    (`pubchem_only`: in PubChem and not in COCONUT, over every key of the answer: pipeline/evaluation/exposure.py).
    Returns, per molecule, "annotated" when an accepted key among its candidates is annotated, "pubchem_only" when the
    accepted keys among them are not, NaN when none is among them; and {(molecule, key): annotated} of those keys."""
    from pipeline.isomer_rank import score as SC
    keys = sorted({k for v in accepted.values() for k in v})
    c = pq.read_table(tree / ds / VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", *SC.ANNOTATION_FLAGS],
                      filters=[("key", "in", keys)]).to_pandas()
    c = c[[k in accepted.get(m, ()) for m, k in zip(c.molecule_id, c.key)]].drop_duplicates(["molecule_id", "key"])
    c["ann"] = SC.annotated({f: c[f].to_numpy() for f in SC.ANNOTATION_FLAGS})
    per = c.groupby("molecule_id").ann.any().map({True: "annotated", False: "pubchem_only"})
    return per, {(m, k): bool(a) for m, k, a in zip(c.molecule_id, c.key, c.ann)}


def accepted_answers(ds: str) -> dict:
    from pipeline.evaluation import catalog
    return catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()


def counts_add_up(d: pd.DataFrame, sel: np.ndarray) -> bool:
    return int(sel.sum()) == sum(int((sel & (d.klass == k).to_numpy()).sum()) for k in ("annotated", "pubchem_only", "unknown"))


# ------------------------------------------------------------------------------------------------------- actions

def read_record() -> dict:
    return json.loads(RECORD.read_text()) if RECORD.exists() else {}


def write(rec: dict) -> None:
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    PAGE.write_text(markdown(rec))
    log(f"wrote {RECORD.relative_to(ROOT)} and {PAGE.relative_to(ROOT)}")


def cmd_development(a) -> None:
    rec = read_record()
    if rec.get("external"):
        raise SystemExit("the external check is read: the development reading is not written again")
    tree = Path(a.tree)
    out = {"date": datetime.date.today().isoformat(), "git_commit": git_commit(), "tree": str(tree), "runs": {}, "datasets": {}, "checks": {}}
    for ds in DEVELOPMENT:
        out["runs"][ds] = {tag or "base": check_run(tree, ds, tag) for tag in (None, *TREATMENTS)}
        d = molecules(tree, ds)
        dev = d.fold.isin([str(k) for k in range(5)]).to_numpy()
        strata = {"every": dev}
        if ds in NEVER_SEEN_READ:
            strata["never_seen"] = dev & ~d.trained_on.to_numpy()
        acc = accepted_answers(ds)
        stage_class, key_class = stage_classes(tree, ds, acc)
        d["stage_class"] = stage_class.reindex(d.index)
        out["datasets"][ds] = {k: compare(d, s, TREATMENTS) for k, s in strata.items()}
        out["checks"][ds] = {"base_equals_the_branch_reading": same_as_reading(d, ds),
                             "annotated_answers_lower": {tag: annotated_lower(tree, ds, d[dev], tag, acc, key_class) for tag in TREATMENTS},
                             "counts_by_class_add_up": all(counts_add_up(d, s) for s in strata.values())}
        log(f"{ds}: " + json.dumps({k: {tag: v["every"][tag]["difference"] for tag in TREATMENTS} for k, v in out["datasets"][ds].items()}))
    rec.update({"registration": REGISTRATION, "base": SET, "treatments": {t: list(v) for t, v in TREATMENTS.items()}, "checks_rule": CHECKS, "development": out})
    write(rec)


def cmd_external(a) -> None:
    rec = read_record()
    if not rec.get("development"):
        raise SystemExit("the development reading is not written yet: run `development` first")
    if rec.get("external_started"):
        raise SystemExit(f"the external check was read (started {rec['external_started']}): it is read once")
    tree = Path(a.tree)
    runs = {ds: {tag or "base": check_run(tree, ds, tag) for tag in (None, *TREATMENTS)} for ds in EXTERNAL}  # every run there and checked first
    rec["external_started"] = datetime.datetime.now().isoformat(timespec="seconds")
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")  # marked as started before any answer is read
    out = {"date": datetime.date.today().isoformat(), "git_commit": git_commit(), "runs": runs, "datasets": {}, "checks": {}}
    for ds in EXTERNAL:
        d = molecules(tree, ds)
        every = np.ones(len(d), bool)
        strata = {"every": every}
        if ds == "casmi2022_transfer":
            stratum = ~d.trained_on.to_numpy() & d.reachable.to_numpy() & d.no_reference_left.to_numpy()
            strata.update({"stratum": stratum, "key_row": stratum & (d.klass == "annotated").to_numpy(),
                           "stratum_pubchem_only": stratum & (d.klass == "pubchem_only").to_numpy()})
        acc = accepted_answers(ds)
        stage_class, key_class = stage_classes(tree, ds, acc)
        d["stage_class"] = stage_class.reindex(d.index)
        out["datasets"][ds] = {k: compare(d, s, TREATMENTS) for k, s in strata.items()}
        out["checks"][ds] = {"base_equals_the_branch_reading": same_as_reading(d, ds),
                             "annotated_answers_lower": {tag: annotated_lower(tree, ds, d, tag, acc, key_class) for tag in TREATMENTS},
                             "counts_by_class_add_up": all(counts_add_up(d, s) for s in strata.values())}
    key = {tag: out["datasets"]["casmi2022_transfer"]["key_row"]["every"][tag] for tag in TREATMENTS}
    pub = {tag: out["datasets"]["casmi2022_transfer"]["stratum_pubchem_only"]["every"][tag] for tag in TREATMENTS}
    out["forecasts"] = {tag: forecast(key[tag]) for tag in TREATMENTS}
    out["rule"] = submission_rule(out["forecasts"], key)
    out["probe"] = probe(key["annotated_first"], pub["annotated_first"])
    rec["external"] = out
    write(rec)


def forecast(row: dict) -> dict:
    d = row["difference"]
    return {"key_row_difference": d, "key_row_interval": row["interval"], "at_0.57": round(BOARD + FACTOR * d, 4),
            "range_0.26_to_0.35": [round(BOARD + RANGE[0] * d, 4), round(BOARD + RANGE[1] * d, 4)], "gain_at_0.57": round(FACTOR * d, 4), "rule": FORECAST}


def submission_rule(forecasts: dict, key: dict) -> dict:
    eligible = {tag: bool(f["gain_at_0.57"] >= NOISE and key[tag]["interval"][0] > 0) for tag, f in forecasts.items()}
    order = list(TREATMENTS)  # the tie rule: the larger share first
    best = max((t for t in order if eligible[t]), key=lambda t: (forecasts[t]["at_0.57"], -order.index(t)), default=None)
    return {"eligible": eligible, "proposed": best, "rule": RULE}


def probe(key: dict, pub: dict) -> dict:
    x, y = key["difference"], -pub["difference"]
    table = {f"{s:g}": {f"{k:g}": round(BOARD + k * ((1 - s) * x - s * y), 4) for k in (FACTOR, *RANGE)} for s in PROBE_SHARES}
    spread = {f"{k:g}": (round(NOISE / (k * (x + y)), 3) if x + y > 0 else None) for k in (FACTOR, *RANGE)}
    return {"X": round(x, 4), "Y": round(y, 4), "X_interval": key["interval"], "Y_interval": [round(-pub["interval"][1], 4), round(-pub["interval"][0], 4)],
            "n_annotated": key["n"], "n_pubchem_only": pub["n"], "board_by_share": table, "share_moved_by_the_board_noise": spread, "rule": PROBE}


def cmd_dry_run(a) -> None:
    from pipeline import submission
    rec = read_record()
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    before, after, treat = (Path(x) for x in (a.before, a.after, a.treatment))
    stage = lambda d: json.loads((d / "isomer_rank" / "record.json").read_text())["config"]  # noqa: E731
    s = pd.read_csv(treat / "submission.csv")
    submission.check(s, a.spectra)  # raises unless it passes (the guesses parse in RDKit here)
    b, t = pd.read_csv(after / "submission.csv"), s
    first = lambda x: x.set_index("molecule_id").smiles.str.split(";").str[0]  # noqa: E731
    rec["dry_runs"] = {"date": datetime.date.today().isoformat(), "spectra": str(a.spectra),
                       "before": {"dir": str(before), "sha256": sha(before / "submission.csv"), "git_commit": json.loads((before / "isomer_rank" / "record.json").read_text()).get("git_commit"),
                                  "weights_set": stage(before)["weights_set"]},
                       "after": {"dir": str(after), "sha256": sha(after / "submission.csv"), "git_commit": json.loads((after / "isomer_rank" / "record.json").read_text()).get("git_commit"),
                                 "weights_set": stage(after)["weights_set"], "q": stage(after)["q"], "annotated_first": bool(stage(after).get("annotated_first", False))},
                       "default_path_byte_for_byte": sha(before / "submission.csv") == sha(after / "submission.csv"),
                       "treatment": {"dir": str(treat), "sha256": sha(treat / "submission.csv"), "q": stage(treat)["q"],
                                     "annotated_first": bool(stage(treat).get("annotated_first", False)), "weights_set": stage(treat)["weights_set"],
                                     "passes_the_check": True, "molecules": int(len(s)),
                                     "first_guess_differs_from_the_default": int((first(b) != first(t).reindex(first(b).index)).sum())}}
    if a.also:
        also = Path(a.also)
        rec["dry_runs"]["also"] = {"dir": str(also), "sha256": sha(also / "submission.csv"), "q": stage(also)["q"],
                                   "annotated_first": bool(stage(also).get("annotated_first", False)), "weights_set": stage(also)["weights_set"],
                                   "simulated_in_the_run": ((stage(also).get("simulated") or {}).get("simulation") or {}).get("simulated_here"),
                                   "stores": ((stage(also).get("simulated") or {}).get("stores")),
                                   "same_as_the_treatment_byte_for_byte": sha(also / "submission.csv") == sha(treat / "submission.csv")}
    write(rec)


# ------------------------------------------------------------------------------------------------------- the page

def fmt(r: dict) -> str:
    if not r.get("n"):
        return "– (n 0)"
    lo, hi = r["interval"]
    return f"{r['base']:.3f} → {r['new']:.3f}, {r['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}] ({r['higher']} up, {r['lower']} down; n {r['n']})"


def table(datasets: dict, strata: dict) -> list[str]:
    L = ["| dataset | molecules | answers | " + " | ".join(TREATMENTS[t][0] for t in TREATMENTS) + " |", "|---|---|---|" + "---|" * len(TREATMENTS)]
    for ds, v in datasets.items():
        for k, what in strata.items():
            if k not in v:
                continue
            for c, cname in CLASSES.items():
                L.append(f"| {NAMES[ds]} | {what} | {cname} | " + " | ".join(fmt(v[k][c][t]) for t in TREATMENTS) + " |")
    return L


def classes_table(datasets: dict, strata: dict) -> list[str]:
    """How often the readings' class of the answer (the evaluation build's) and the stage's class disagree, per stratum."""
    L = ["| dataset | molecules | annotated answers (the readings' class) | of them, the stage scores PubChem-only | PubChem-only answers | of them, the stage "
         "scores annotated | answers not among the candidates |", "|---|---|---:|---:|---:|---:|---:|"]
    for ds, v in datasets.items():
        for k, what in strata.items():
            if k not in v or "the_stage_s_class" not in v[k]:
                continue
            c, s = v[k]["by_class_count"], v[k]["the_stage_s_class"]
            L.append(f"| {NAMES[ds]} | {what} | {c['annotated']} | {s['annotated_answers_it_scores_pubchem_only']} | {c['pubchem_only']} | "
                     f"{s['pubchem_only_answers_it_scores_annotated']} | {s['answers_not_among_the_candidates']} |")
    return L


def checks_lines(checks: dict) -> list[str]:
    L = ["| dataset | the base equals the branch's reading | annotated answers ranked lower, library off (all; the stage scores the answer PubChem-only; "
         "explained by a changed shortlist; unexplained): " + ", ".join(TREATMENTS[t][0] for t in TREATMENTS) + " | counts by class add up |", "|---|---|---|---|"]
    for ds, c in checks.items():
        s = c["base_equals_the_branch_reading"]
        low = "; ".join(f"{x['lower']}, {x['stage_scores_it_pubchem_only']}, {x['explained']}, {len(x['unexplained'])}"
                        + (f" ({', '.join(x['unexplained'][:5])})" if x["unexplained"] else "") for x in c["annotated_answers_lower"].values())
        L.append(f"| {NAMES[ds]} | {'yes' if s['same_molecules'] and s['places_that_differ'] == 0 else 'NO'} ({s['molecules']} molecules, {s['places_that_differ']} differ) | "
                 f"{low} | {'yes' if c['counts_by_class_add_up'] else 'NO'} |")
    kinds = {}
    for c in checks.values():
        for x in c["annotated_answers_lower"].values():
            for k, n in x["kinds"].items():
                kinds[k] = kinds.get(k, 0) + n
    if kinds:
        L += ["", "Why the answers the stage scores annotated and that ranked lower did (a molecule can count under two): "
              + "; ".join(f"{k}: {n}" for k, n in kinds.items()) + ".", "",
              "**Two definitions of the class.** The readings split the answers by the evaluation build's class (`pubchem_only`: in PubChem and not in "
              "COCONUT, over every key of the answer), the one the standard page and the key row use. The share acts on the stage's class (any of the 13 "
              "database flags of `score.ANNOTATION_FLAGS` on the candidate's own key). Where they disagree, an \"annotated\" answer can be one the stage "
              "scores PubChem-only, and it falls by design. The tables give, per stratum, how many answers the two classes put differently."]
    return L


def markdown(rec: dict) -> str:
    dev = rec.get("development") or {}
    ext = rec.get("external") or {}
    L = ["# A lower class share for PubChem-only candidates: the readings", "",
         f"By the registration [{REGISTRATION.split('/')[-1]}](../../docs/pubchem-only-share.md), committed before any treatment was run or read. Written by "
         "[`scripts/pubchem_only_share.py`](scripts/pubchem_only_share.py) from [`pubchem_only_share.json`](pubchem_only_share.json).", "",
         f"**The base** is the default set `{SET}` at the shipped class share (one third), public board {BOARD}. **The treatments** are the same set, every weight "
         "held: the share 0.15, the share 0.05, and annotated first (every annotated candidate of a molecule before every PubChem-only one, each class by its own "
         "score: the limit of a share of 0). Board-like MRR@25 (the library rule, the query's own twins hidden, an unreachable answer scored 0), each treatment "
         "against the base, paired by molecule [95 % interval from 2,000 resamples, seed 0].", ""]
    if ext:
        L += result_lines(rec) + summary_lines(ext)
    if dev:
        L += ["## The development folds", "", f"Folds 0 to 4. Read on {dev['date']}, before the external check.", "",
              *table(dev["datasets"], {"every": "every molecule", "never_seen": "the ranker never saw"}), "",
              "The two classes of the answers (below, \"Two definitions of the class\"):", "",
              *classes_table(dev["datasets"], {"every": "every molecule", "never_seen": "the ranker never saw"}), "",
              "### The checks", "", *checks_lines(dev["checks"]), ""]
    if ext:
        L += ["## The external check (read once)", "", f"Read on {ext['date']}.", "",
              *table(ext["datasets"], {"every": "every molecule", "key_row": "**the key row**: never seen, reachable, no reference spectrum left, annotated answer",
                                       "stratum_pubchem_only": "the same stratum, PubChem-only answer", "stratum": "the stratum, both classes"}), "",
              "The two classes of the answers:", "",
              *classes_table(ext["datasets"], {"every": "every molecule", "key_row": "the key row", "stratum_pubchem_only": "the same stratum, PubChem-only answer"}), "",
              "### The checks", "", *checks_lines(ext["checks"]), ""]
    if rec.get("dry_runs"):
        r = rec["dry_runs"]
        t = r["treatment"]
        L += ["## The Kaggle path: the local dry runs", "",
              f"On the public test file ({r['spectra']}), {r['date']}. The default path before the change (commit {r['before']['git_commit']}) and after it "
              f"(commit {r['after']['git_commit']}): `submission.csv` {'the same byte for byte' if r['default_path_byte_for_byte'] else 'NOT the same'} "
              f"(SHA-256 {r['before']['sha256'][:12]}… and {r['after']['sha256'][:12]}…). The treatment run (q {t['q']:.4g}, annotated first {t['annotated_first']}) "
              f"passes the submission's own check ({t['molecules']} molecules, every guess parsed in RDKit); its first guess differs from the default path's for "
              f"{t['first_guess_differs_from_the_default']} molecules."
              + ("" if not r.get("also") else
                 f" The same treatment run as the notebook would run it ({r['also']['dir']}: the SHARE line `kaggle_upload.py notebook --share` writes, "
                 f"`notebook.share_options`, `submission.run` from the extracted `code.zip`, no store of simulations: {r['also']['simulated_in_the_run']} "
                 f"structures simulated in the run) writes {'the same `submission.csv` byte for byte' if r['also']['same_as_the_treatment_byte_for_byte'] else 'ANOTHER submission.csv'}."), ""]
    L += ["## The runs read", "", "Each checked before it was read: the set, the share, the class order, the library off, the tree's candidates.", ""]
    for part in (dev, ext):
        for ds, runs in (part.get("runs") or {}).items():
            for tag, r in runs.items():
                L.append(f"- {NAMES[ds]}, {'the base' if tag == 'base' else TREATMENTS[tag][0]}: `{r['run']}` (q {r['q']:.4g}, annotated first {r['annotated_first']}; "
                         f"GLACIER: {r['glacier_structures']} structures, {r['simulated_here']} simulated in the run; commit {r['git_commit']})")
    return "\n".join(L) + "\n"


def result_lines(rec: dict) -> list[str]:
    """The result in a few sentences, from the record."""
    ext, dev = rec["external"], rec["development"]
    c22 = ext["datasets"]["casmi2022_transfer"]
    key, pub = c22["key_row"]["every"], c22["stratum_pubchem_only"]["every"]
    say = lambda r: f"{r['difference']:+.3f} [{r['interval'][0]:+.3f}, {r['interval'][1]:+.3f}]"  # noqa: E731
    names = [TREATMENTS[t][0] for t in TREATMENTS]
    enveda = dev["datasets"]["enveda_natural_products"]["every"]["every"]
    pnp = dev["datasets"]["public_natural_products"]["never_seen"]["every"]
    return ["## The result", "",
            f"Lowering the PubChem-only share helps the annotated answers little and costs the PubChem-only answers much. On CASMI 2022 transfer's key row "
            f"(172 annotated answers) the paired differences of {', '.join(names)} are " + ", ".join(say(key[t]) for t in TREATMENTS) + "; on the 201 "
            "PubChem-only answers of the same stratum they are " + ", ".join(say(pub[t]) for t in TREATMENTS) + ". Even annotated first, which sets every "
            "annotated candidate above every PubChem-only one, gains little on the key row: what holds those answers below the first place is mostly other "
            "annotated candidates, which the share does not move. On the development folds "
            f"Enveda natural products reads " + ", ".join(say(enveda[t]) for t in TREATMENTS) + " and the never-seen molecules of Public natural products "
            + ", ".join(say(pnp[t]) for t in TREATMENTS) + ". The forecasts lie within the board's noise of the base's 0.409, so by the registered rule "
            + ("no treatment is proposed and the share stays one third." if not ext["rule"]["proposed"] else
               f"{TREATMENTS[ext['rule']['proposed']][0]} is proposed for submission."), ""]


def summary_lines(ext: dict) -> list[str]:
    f, rule, p = ext["forecasts"], ext["rule"], ext["probe"]
    L = ["## The forecasts and the submission rule", "",
         f"The forecast: {FORECAST}. Board differences under {NOISE} are noise. The rule: {RULE}.", "",
         "| treatment | the key row (172): the paired gain [interval] | the forecast at 0.57 | the range at 0.26 to 0.35 | 0.57 × gain ≥ 0.03 and interval above 0 |",
         "|---|---|---:|---|---|"]
    for t, v in f.items():
        lo, hi = v["key_row_interval"]
        L.append(f"| {TREATMENTS[t][0]} | {v['key_row_difference']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {v['at_0.57']:.3f} | {v['range_0.26_to_0.35'][0]:.3f} to "
                 f"{v['range_0.26_to_0.35'][1]:.3f} | {'yes' if rule['eligible'][t] else 'no'} |")
    L += ["", f"**What the rule gives: {'propose ' + TREATMENTS[rule['proposed']][0] + ' for submission' if rule['proposed'] else 'no treatment is proposed'}.** "
          + ("Submitting is the user's call. The rule picks among three treatments on the external check, so the proposed one's gain is a little flattered."
             if rule["proposed"] else f"No treatment's gain on the key row reaches {NOISE / FACTOR:.3f}, the gain whose forecast move ({FACTOR} × gain) is the board's "
             f"noise of {NOISE}; every forecast lies within {NOISE} of the base's {BOARD}."), "",
          "### The probe reading of annotated first", "",
          f"X = {p['X']:+.3f} [{p['X_interval'][0]:+.3f}, {p['X_interval'][1]:+.3f}], the gain on the key row's {p['n_annotated']} annotated answers; "
          f"Y = {p['Y']:+.3f} [{p['Y_interval'][0]:+.3f}, {p['Y_interval'][1]:+.3f}], the loss on the same stratum's {p['n_pubchem_only']} PubChem-only answers. "
          f"The board score of annotated first if a share s of the hidden test's answers is PubChem-only: {PROBE}.", "",
          "| s | at k = 0.57 | at k = 0.26 | at k = 0.35 |", "|---:|---:|---:|---:|"]
    for s, v in p["board_by_share"].items():
        L.append(f"| {s} | {v['0.57']:.3f} | {v['0.26']:.3f} | {v['0.35']:.3f} |")
    sp = p["share_moved_by_the_board_noise"]
    L += ["", f"**How weak the estimate would be.** One board score B estimates s = (k X − (B − {BOARD})) / (k (X + Y)). The board's noise of {NOISE} moves that "
          f"estimate by {sp['0.57']} at k = 0.57 ({sp['0.26']} at 0.26, {sp['0.35']} at 0.35). k is itself known only to lie between about 0.26 and 0.57, and it "
          "scales the answer. CASMI 2022 transfer is not the hidden test (other instruments, other documentation), and the hidden test's answers that are in no "
          "database score 0 under every treatment, diluting X and Y alike. The estimate is a probe, not a rule.", ""]
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("development", "external", "dry-run", "page"))
    ap.add_argument("--tree", default=str(TREE), help="pipeline_readings.py's tree of the branch (default %(default)s)")
    ap.add_argument("--before", help="dry-run: the default path's output before the change")
    ap.add_argument("--after", help="dry-run: the default path's output after it")
    ap.add_argument("--treatment", help="dry-run: the proposed treatment's output (or annotated first's)")
    ap.add_argument("--spectra", help="dry-run: the public test file")
    ap.add_argument("--also", help="dry-run: another run of the same treatment (the notebook's path from code.zip)")
    a = ap.parse_args()
    if a.action == "development":
        cmd_development(a)
    elif a.action == "external":
        cmd_external(a)
    elif a.action == "dry-run":
        cmd_dry_run(a)
    else:
        write(read_record())


if __name__ == "__main__":
    main()
