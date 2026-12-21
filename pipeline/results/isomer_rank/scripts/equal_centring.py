"""The equal centring of the fragment, loss and analogue terms against the probability centring, measured on its own
(pipeline/docs/ranking-stage-decoupled.md, sections 3 and 6), by the criterion fixed on 14 November 2026 before any
run (CRITERION, copied word for word into the record and the page).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/equal_centring.py weights --fits DIR --tree TREE [--out OUT]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/equal_centring.py run --tree TREE --spectra-runs RUNS --reference R \
      --cosines C --structures S [--out OUT] [--datasets ...] [--configs ...] [--processes 16]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/equal_centring.py report --tree TREE --evaluation E --fits DIR [--out OUT]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/equal_centring.py external --tree TREE --spectra-runs RUNS ... --evaluation E

The two centrings (pipeline/isomer_rank/shortlist.py): `probability`, each shortlisted candidate of a formula weighs
its probability under the ranker's score (the shipped sets'); `equal`, each weighs the same. f, l and an of each
centring are fitted by `fit.py --fit fragments --centring NAME` (DIR/<centring>/joint_frag and joint_ana: the weights
fitted without each molecule's fold; the equal centring's record is fit_evidence_equal_centring.json). The runs, each
the ranking stage with the library on and the query's own twins hidden (the board-like condition), the analogue search
without the molecule's own reference spectra, the ranker's cosines from the caches, over TREE's candidates (a tree of
pipeline_readings.py):

  fragments_analogues_equal_oof        ranker-fragments-analogues' terms, the equal centring, f, l, an without the fold
  fragments_analogues_probability_oof  the same, the probability centring
  fragments_equal_oof                  ranker-fragments' terms (f, l), the equal centring, without the fold
  fragments_probability_oof            the same, the probability centring
  fragments_analogues_equal_all        the equal centring with f, l and an fitted on every development fold, for every
                                       molecule (the external read's, and set beside ranker-fragments-analogues as
                                       shipped on the development datasets)

and, read and not run here, ranker-fragments-analogues as shipped: TREE/<dataset>/up_to_3_spectra/
isomer_rank_ranker_fragments_analogues_twins_run (refactor_check.py's run, the probability centring).

weights   the per-molecule weights of fragments_analogues_equal_all (OUT/weights/equal_all/<dataset>.parquet): the
          shipped `ranker` set's a, lambda, b and q, the equal fit's f, l and an on every development fold, the equal
          centring; for every molecule of the six datasets' candidates (no answer is read).
run       the runs above on the development datasets (or --datasets, --configs) into OUT/<dataset>/isomer_rank_<run>/;
          a run whose record is there is kept. Each run names its centring to the stage, which refuses a weights file
          of another (stage.py --centring). --code names the checkout whose stage runs (default this one).
report    the board-like MRR@25 per molecule of every run (the place of the first accepted answer among the 100 kept,
          its reciprocal up to 25, 0 for an unreachable answer), paired by molecule (2,000 bootstrap resamples, seed
          0): the criterion on Enveda natural products and Public natural products, and the readings beside it.
          Writes pipeline/results/isomer_rank/equal_centring.json and .md. Reads the development datasets only.
external  once, after `report`: the form the criterion keeps, read on CASMI 2022 transfer and CASMI 2017 (runs
          fragments_analogues_equal_all there first). Refuses when the record already holds the external read, or
          holds no criterion verdict yet.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import RESULTS  # noqa: E402

VIEW = "up_to_3_spectra"
DEVELOPMENT = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}
OUT = ROOT / "build" / "centring"
NAME = "equal_centring"
SHIPPED_RUN = "ranker_fragments_analogues_twins_run"  # refactor_check.py's run of the shipped set, twins hidden
RUNS = {  # run: (the weights' directory under --fits or OUT/weights, the centring)
    "fragments_analogues_equal_oof": ("equal/joint_ana", "equal"),
    "fragments_analogues_probability_oof": ("probability/joint_ana", "probability"),
    "fragments_equal_oof": ("equal/joint_frag", "equal"),
    "fragments_probability_oof": ("probability/joint_frag", "probability"),
    "fragments_analogues_equal_all": ("equal_all", "equal"),
}
DEVELOPMENT_RUNS = tuple(RUNS)
BOOT, SEED = 2000, 0
BAR = -0.02
CRITERION = (
    "> Equal-weight centring is adopted for every set of weights fitted from now on when both of these hold. The reading is board-like MRR@25 "
    "(the library rule, the query's own twins hidden), on molecules the ranker never saw, paired by molecule, with a 95 % interval from 2,000 "
    "bootstrap resamples (seed 0). Each side uses its own f, l and an, fitted on the natural-product development datasets by `fit.py --fit "
    "fragments` without the molecule's fold. The set is `ranker-fragments-analogues`.\n>\n"
    "> (a) On Enveda natural products, the lower end of the interval of (equal centring − probability centring) is above −0.02.\n"
    "> (b) On Public natural products, the lower end of the same interval is above −0.02.\n>\n"
    "> If (a) or (b) fails, the probability centring stays for new fits too, and the result is reported.\n>\n"
    "> Then the form that the criterion keeps is read once on CASMI 2022 transfer and CASMI 2017: equal centring with its weights fitted on all "
    "development folds against `ranker-fragments-analogues` as shipped, paired, on every molecule and on the key row. This read chooses "
    "nothing. If the key row's lower end is below −0.02, equal centring is not used in a set proposed for submission until the user decides.")
STRATA = {"every": "every molecule (folds 0 to 4)", "never_seen": "the ranker never saw (folds 0 to 4)",
          "key_like": "never seen, no reference spectrum left, reachable, annotated answer (folds 0 to 4)"}
EXTERNAL_STRATA = {"every": "every molecule", "never_seen": "the ranker never saw",
                   "key_row": "never seen, no reference spectrum left, reachable, annotated answer (the key row)"}
RUNNER = """
import json, sys
sys.path.insert(0, sys.argv[1])
from pipeline.isomer_rank import stage
stage.run(**json.loads(sys.argv[2]))
"""


def log(m: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


# ------------------------------------------------------------------------------------------------------- weights

def write_equal_all(a) -> dict:
    """OUT/weights/equal_all/<dataset>.parquet: every molecule of each dataset's candidates, the shipped ranker set's a,
    lambda, b and q, and the equal centring's f, l and an fitted on every development fold."""
    from pipeline.isomer_rank.combiner import BASE, resolve
    fit = json.loads((RESULTS / "fit_evidence_equal_centring.json").read_text())
    if fit["centring"] != "equal":
        raise SystemExit("fit_evidence_equal_centring.json is not a fit of the equal centring")
    full = fit["sets"]["ranker-fragments-analogues"]["all"]
    R = resolve(BASE)
    out = Path(a.out) / "weights" / "equal_all"
    out.mkdir(parents=True, exist_ok=True)
    for ds in DEVELOPMENT + EXTERNAL:
        ids = sorted(pq.read_table(Path(a.tree) / ds / VIEW / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
        pd.DataFrame({"molecule_id": ids, "fold": -1, "a": R["a"], "lambda": R["lambda"], "q": R["q"], "b": R["b"], "f": full["f"], "l": full["l"],
                      "an": full["an"], "centring": "equal"}).to_parquet(out / f"{ds}.parquet", index=False)
    log(f"wrote {out}: f {full['f']}, l {full['l']}, an {full['an']}")
    return {k: full[k] for k in ("f", "l", "an")}


# ---------------------------------------------------------------------------------------------------------- runs

def weights_file(run: str, ds: str, a) -> Path:
    sub, _ = RUNS[run]
    return (Path(a.out) / "weights" / sub if sub == "equal_all" else Path(a.fits) / sub) / f"{ds}.parquet"


def run_one(run: str, ds: str, a) -> float:
    out = Path(a.out) / ds / f"isomer_rank_{run}"
    if (out / "record.json").exists():
        log(f"{out}: there")
        return 0.0
    tree = Path(a.tree) / ds / VIEW
    kw = {"candidates": str(tree / "formula_to_isomer"), "spectra": str(Path(a.spectra_runs) / ds / VIEW / "spectra"), "out": str(out),
          "reference": a.reference, "hide": str(tree / "hide_twins.parquet"), "weights": str(weights_file(run, ds, a)),
          "cosines": str(Path(a.cosines) / ds), "threads": a.processes, "processes": a.processes, "centring": RUNS[run][1],
          "analogue_reference": a.reference, "analogue_hide": str(tree / "hide_noref.parquet"), "structures": a.structures}
    env = {**os.environ, "NUMBA_CACHE_DIR": str(Path(a.numba_cache).resolve())} if a.numba_cache else None
    t = time.time()
    r = subprocess.run([sys.executable, "-I", "-B", "-c", RUNNER, str(Path(a.code).resolve()), json.dumps(kw)], env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{out}: the stage failed\n{r.stderr[-4000:]}")
    log(f"{out}: {time.time() - t:.0f} s")
    return round(time.time() - t, 1)


# -------------------------------------------------------------------------------------------------------- report

def population(ds: str, evaluation) -> pd.DataFrame:
    from pipeline.evaluation import catalog
    kw = {} if evaluation is None else {"root": evaluation}
    p = catalog.population(ds, **kw)
    p = p[p.in_primary_denominator].set_index("case_id")
    d = pd.DataFrame(index=p.index)
    d["fold"] = p.fold.astype(str)
    d["trained_on"] = (p.in_cleaned_reference.fillna(False).astype(bool) & ~p.in_legacy_tier1.fillna(False).astype(bool)
                       & ~p.in_legacy_tier2.fillna(False).astype(bool))
    d["reachable"] = p.structure_availability.eq("independently_available")
    d["no_reference_left"] = p.n_target_references_surviving.fillna(0).eq(0)
    d["pubchem_only"] = p.pubchem_only.fillna(False).astype(bool)
    acc = catalog.answers(ds, **kw).groupby("case_id").metric_key.agg(set).to_dict()
    d["accepted"] = [acc.get(m, set()) for m in d.index]
    return d


def first_rows(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = pq.read_table(run_dir / "ranked.parquet", columns=["molecule_id", "rank", "key", "formula_key"]).to_pandas()
    return t, t[t["rank"] == 1].set_index("molecule_id")


def board_like(t: pd.DataFrame, pop: pd.DataFrame) -> pd.Series:
    """The board-like reciprocal rank per molecule: 1 / the place of the first accepted answer among the kept
    candidates, up to 25; 0 beyond, when absent, and for an answer not reachable."""
    hit = t[[k in pop.accepted.get(m, ()) for m, k in zip(t.molecule_id, t.key)]]
    place = hit.groupby("molecule_id")["rank"].min().reindex(pop.index).astype(float)
    rr = np.where(place.to_numpy() <= 25, 1.0 / place.to_numpy(), 0.0)
    return pd.Series(np.where(pop.reachable.to_numpy(), np.nan_to_num(rr), 0.0), index=pop.index)


def paired(base: np.ndarray, new: np.ndarray) -> dict:
    """evaluation_refit.paired: the paired difference, its 95 % interval from BOOT resamples of the molecules (seed SEED)."""
    from pipeline.results.isomer_rank.scripts.evaluation_refit import paired as p
    return p(base, new)


def strata(pop: pd.DataFrame, development: bool) -> dict:
    fold = pop.fold.isin([str(k) for k in range(5)]).to_numpy() if development else np.ones(len(pop), bool)
    never = fold & ~pop.trained_on.to_numpy()
    key = never & pop.no_reference_left.to_numpy() & pop.reachable.to_numpy() & ~pop.pubchem_only.to_numpy()
    return {"every": fold, "never_seen": never, ("key_like" if development else "key_row"): key}


def compare(rr: dict, sel: dict, base: str, new: str) -> dict:
    return {s: paired(rr[base].to_numpy()[m], rr[new].to_numpy()[m]) for s, m in sel.items()}


def first_guess_changes(firsts: dict, base: str, new: str, ids) -> dict:
    a, b = firsts[base].reindex(ids), firsts[new].reindex(ids)
    have = a.key.notna() & b.key.notna()
    changed = have & (a.key != b.key)
    other_formula = changed & (a.formula_key != b.formula_key)
    return {"molecules": int(have.sum()), "first_guess_changed": int(changed.sum()), "of_them_between_two_formulas": int(other_formula.sum()),
            "of_them_within_one_formula": int((changed & ~other_formula).sum())}


def read_dataset(ds: str, runs: dict, a, development: bool) -> dict:
    pop = population(ds, a.evaluation)
    rr, firsts, read = {}, {}, {}
    for name, path in runs.items():
        t, f = first_rows(path)
        rr[name], firsts[name], read[name] = board_like(t, pop), f, str(path)
    return {"pop": pop, "rr": rr, "firsts": firsts, "read": read, "sel": strata(pop, development)}


def fits_summary(a) -> dict:
    """The f, l and an of each centring (on every fold and without each), their mean log-probability, and the shipped
    fit's."""
    out = {}
    for label, path in (("shipped (13 November 2026, the probability centring)", RESULTS / "fit_evidence_evaluation.json"),
                        ("probability, fitted again", Path(a.fits) / "probability" / "record.json"),
                        ("equal", RESULTS / "fit_evidence_equal_centring.json")):
        rec = json.loads(Path(path).read_text())
        sets = rec.get("sets") or {{"2": "ranker-fragments", "3": "ranker-fragments-analogues"}[t]: v for t, v in rec["tiers"].items()}
        out[label] = {"record": str(path), "centring": rec.get("centring", "probability"),
                      "sets": {s: {"all": {k: x["all"][k] for k in (*x["weights"], "sets", "mean_log_probability_of_the_answer_within_its_set")},
                                   "without_each_fold": {f: {k: v[k] for k in x["weights"]} for f, v in x["folds_fit"].items()},
                                   "within_set": x["all"]["within_set"]} for s, x in sets.items()}}
    return out


def cmd_report(a) -> None:
    t0 = time.time()
    rec = {"what": "the equal centring of the fragment, loss and analogue terms against the probability centring (pipeline/results/isomer_rank/scripts/"
                   "equal_centring.py)", "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "criterion": CRITERION,
           "reading": "board-like MRR@25: the library rule with the query's own twins hidden, the place of the first accepted answer among the 100 kept, "
                      "its reciprocal up to 25, 0 for an answer not reachable; paired by molecule, 2,000 bootstrap resamples (seed 0)",
           "tree": str(a.tree), "out": str(a.out), "fits": fits_summary(a), "development": {}, "runs_read": {}}
    keep = {}
    for ds in DEVELOPMENT:
        runs = {r: Path(a.out) / ds / f"isomer_rank_{r}" for r in DEVELOPMENT_RUNS}
        runs["shipped"] = Path(a.tree) / ds / VIEW / f"isomer_rank_{SHIPPED_RUN}"
        x = read_dataset(ds, runs, a, development=True)
        rec["runs_read"][ds] = x["read"]
        rr, sel, ids = x["rr"], x["sel"], x["pop"].index
        rec["development"][ds] = {
            "molecules": {s: int(m.sum()) for s, m in sel.items()},
            "fragments_analogues_out_of_fold": compare(rr, sel, "fragments_analogues_probability_oof", "fragments_analogues_equal_oof"),
            "fragments_out_of_fold": compare(rr, sel, "fragments_probability_oof", "fragments_equal_oof"),
            "shipped_weights": compare(rr, sel, "shipped", "fragments_analogues_equal_all"),
            "first_guess": {"fragments_analogues_out_of_fold": first_guess_changes(x["firsts"], "fragments_analogues_probability_oof",
                                                                                    "fragments_analogues_equal_oof", ids),
                            "fragments_out_of_fold": first_guess_changes(x["firsts"], "fragments_probability_oof", "fragments_equal_oof", ids),
                            "shipped_weights": first_guess_changes(x["firsts"], "shipped", "fragments_analogues_equal_all", ids)}}
        keep[ds] = rec["development"][ds]["fragments_analogues_out_of_fold"]["never_seen"]
        log(f"{ds}: read ({time.time() - t0:.0f} s)")
    a_ = keep["enveda_natural_products"]
    b_ = keep["public_natural_products"]
    holds = {"a": bool(a_["interval"][0] > BAR), "b": bool(b_["interval"][0] > BAR)}
    rec["verdict"] = {"a_enveda_natural_products": {**a_, "holds": holds["a"]}, "b_public_natural_products": {**b_, "holds": holds["b"]},
                      "equal_centring_adopted_for_new_fits": bool(holds["a"] and holds["b"]),
                      "kept": "equal" if holds["a"] and holds["b"] else "probability"}
    path = RESULTS / f"{NAME}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if "external" in old:  # the external read is kept as it was read; a later report of the development datasets does not erase it
        rec["external"] = old["external"]
    rec["seconds_report"] = round(time.time() - t0, 1)
    rec["note"] = a.note
    path.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    (RESULTS / f"{NAME}.md").write_text(markdown(rec))
    log(f"wrote {path}: (a) {holds['a']}, (b) {holds['b']}")


def cmd_external(a) -> None:
    path = RESULTS / f"{NAME}.json"
    if not path.exists() or "verdict" not in json.loads(path.read_text()):
        raise SystemExit("run `report` first: the external check is read after the criterion's verdict is recorded")
    rec = json.loads(path.read_text())
    if "external" in rec:
        raise SystemExit(f"{path} already holds the external read: it is read once")
    kept = rec["verdict"]["kept"]
    rec["external"] = {"form_read": None, "datasets": {}, "runs_read": {}}
    if kept != "equal":
        rec["external"]["form_read"] = ("none: the criterion keeps the probability centring, the centring of ranker-fragments-analogues as shipped, which "
                                        "the external check has read before; there is no other form to read")
    else:
        rec["external"]["form_read"] = "the equal centring, f, l and an fitted on every development fold, against ranker-fragments-analogues as shipped"
        for ds in EXTERNAL:
            run_one("fragments_analogues_equal_all", ds, a)
            runs = {"shipped": Path(a.tree) / ds / VIEW / f"isomer_rank_{SHIPPED_RUN}",
                    "fragments_analogues_equal_all": Path(a.out) / ds / "isomer_rank_fragments_analogues_equal_all"}
            x = read_dataset(ds, runs, a, development=False)
            rec["external"]["runs_read"][ds] = x["read"]
            rec["external"]["datasets"][ds] = {"molecules": {s: int(m.sum()) for s, m in x["sel"].items()},
                                               "shipped_against_equal": compare(x["rr"], x["sel"], "shipped", "fragments_analogues_equal_all"),
                                               "first_guess": first_guess_changes(x["firsts"], "shipped", "fragments_analogues_equal_all", x["pop"].index)}
        key = rec["external"]["datasets"]["casmi2022_transfer"]["shipped_against_equal"]["key_row"]
        rec["external"]["key_row"] = key
        rec["external"]["key_row_lower_end_above_bar"] = bool(key["interval"][0] > BAR)
        rec["external"]["consequence"] = ("none: the key row's lower end is above -0.02" if key["interval"][0] > BAR else
                                          "the equal centring is not used in a set proposed for submission until the user decides (the key row's lower end "
                                          "is below -0.02)")
    rec["external"]["date"] = datetime.date.today().isoformat()
    rec["external"]["git_commit"] = git_commit()
    path.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    (RESULTS / f"{NAME}.md").write_text(markdown(rec))
    log(f"wrote the external read into {path}")


# ---------------------------------------------------------------------------------------------------------- page

def fmt(r: dict) -> str:
    if not r.get("n"):
        return "–"
    lo, hi = r["interval"]
    return f"{r['base']:.3f} → {r['new']:.3f}, {r['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}] ({r['higher']} up, {r['lower']} down)"


def markdown(rec: dict) -> str:
    v = rec["verdict"]
    dev = rec["development"]
    a_, b_ = v["a_enveda_natural_products"], v["b_public_natural_products"]
    eq = rec["fits"]["equal"]["sets"]["ranker-fragments-analogues"]["all"]
    sh = rec["fits"]["shipped (13 November 2026, the probability centring)"]["sets"]["ranker-fragments-analogues"]["all"]
    same_fit = all(eq[k] == sh[k] for k in ("f", "l", "an"))
    ext = rec.get("external")
    L = ["# The equal centring of the fragment, loss and analogue terms", "",
         f"{rec['date']}. Written by [`scripts/equal_centring.py`](scripts/equal_centring.py) from [`equal_centring.json`](equal_centring.json). "
         "The design: [ranking-stage-decoupled.md](../../docs/ranking-stage-decoupled.md), sections 3 and 6.", ""]
    verdict = ("**Both parts of the criterion hold: the equal centring is adopted for every set of weights fitted from now on.**" if v["equal_centring_adopted_for_new_fits"]
               else "**The criterion fails" + (" on Enveda natural products" if not a_["holds"] else "") + (" and" if not a_["holds"] and not b_["holds"] else "")
               + (" on Public natural products" if not b_["holds"] else "") + ": the probability centring stays for new fits too.**")
    L += [f"**Result.** {verdict} Out of fold, `ranker-fragments-analogues` with the equal centring against the probability centring reads "
          f"{a_['difference']:+.3f} [{a_['interval'][0]:+.3f}, {a_['interval'][1]:+.3f}] on Enveda natural products ({a_['n']} molecules the ranker never "
          f"saw) and {b_['difference']:+.3f} [{b_['interval'][0]:+.3f}, {b_['interval'][1]:+.3f}] on Public natural products ({b_['n']}); the bar is a lower end "
          f"above −0.02. "
          + ("The fit of f, l and an cannot tell the two centrings apart: it works inside one formula's shortlisted candidates, where a centring adds one "
             "constant per term, and "
             f"gives the same weights under both (f {eq['f']}, l {eq['l']}, an {eq['an']}), so the readings measure the centring alone. " if same_fit else
             f"The equal centring's fit gives f {eq['f']}, l {eq['l']}, an {eq['an']} (shipped: f {sh['f']}, l {sh['l']}, an {sh['an']}). ")
          + ("" if not ext else ("The one external read (CASMI 2022 transfer's key row): " + (
              fmt(ext["key_row"]) + "." if ext.get("key_row") else ext["form_read"] + "."))), ""]
    L += ["## The criterion (fixed on 14 November 2026, before any run)", "", rec["criterion"], ""]
    L += ["| part | dataset | molecules the ranker never saw | probability → equal (difference [95 % interval]) | holds |", "|---|---|---:|---|---|",
          f"| (a) | Enveda natural products | {a_['n']} | {fmt(a_)} | {'yes' if a_['holds'] else '**no**'} |",
          f"| (b) | Public natural products | {b_['n']} | {fmt(b_)} | {'yes' if b_['holds'] else '**no**'} |", ""]
    # the fits
    L += ["## The fits of f, l and an", "",
          "`fit.py --fit fragments` under each centring: the same procedure, data and folds as the shipped fit (the natural-product development datasets' "
          "molecules the ranker never saw, inside each answer's same-formula, same-class candidates among the ranker's first 100; GNPS timsTOF stress is not "
          "fitted on; the base run is the `ranker` set without GLACIER's term). The term tables of the equal centring were computed from the same runs of the "
          "`ranker` set as the shipped fit's.", "",
          "| fit | set | f | l | an | comparison sets | mean log-probability of the answer within its set | without each fold (f, l, an) |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for label, x in rec["fits"].items():
        for s, y in x["sets"].items():
            al = y["all"]
            folds = "; ".join(f"{k}: " + ", ".join(str(w[n]) for n in w) for k, w in y["without_each_fold"].items())
            L.append(f"| {label} | `{s}` | {al.get('f', '')} | {al.get('l', '')} | {al.get('an', '')} | {al['sets']} | "
                     f"{al['mean_log_probability_of_the_answer_within_its_set']} | {folds} |")
    L += ["", "Why the fits agree: over the shortlisted candidates of one formula the equal centring and the probability centring differ by one "
          "constant per term (`pipeline/isomer_rank/shortlist.py`), and the fit's softmax runs over the shortlisted candidates of one formula and class, "
          "where a constant cancels. The centring changes only how a candidate stands against the candidates of other formulas, and against those of its "
          "own formula beyond the shortlist (whose terms are 0), which the fit does not see.", ""]
    # beside the criterion
    L += ["## Beside the criterion", "",
          "Board-like MRR@25, probability → equal, paired by molecule [95 % interval]. Development molecules of folds 0 to 4; \"out of fold\": each molecule's "
          "f, l and an fitted without its fold. GNPS timsTOF stress is a stress set and is not fitted on.", ""]
    for key, title in (("fragments_analogues_out_of_fold", "`ranker-fragments-analogues`, out of fold (the criterion's runs)"),
                       ("fragments_out_of_fold", "`ranker-fragments`, out of fold"),
                       ("shipped_weights", "the shipped f, l and an under both centrings (`ranker-fragments-analogues` as shipped against the same numbers "
                                           "with the equal centring" + (")" if same_fit else ": the equal centring's fit on every fold)"))):
        L += [f"**{title}**", "", "| dataset | " + " | ".join(STRATA.values()) + " |", "|---|" + "---|" * len(STRATA)]
        for ds, x in dev.items():
            L.append(f"| {NAMES[ds]} | " + " | ".join(f"{fmt(x[key][s])} (n {x[key][s].get('n', 0)})" for s in STRATA) + " |")
        L.append("")
    L += ["**The first guesses that change** (every molecule of the dataset's primary denominator, all folds)", "",
          "| dataset | comparison | molecules | first guess changed | between two formulas | within one formula |", "|---|---|---:|---:|---:|---:|"]
    for ds, x in dev.items():
        for key, label in (("fragments_analogues_out_of_fold", "`ranker-fragments-analogues`, out of fold"), ("fragments_out_of_fold", "`ranker-fragments`, out of fold"),
                           ("shipped_weights", "the shipped weights")):
            g = x["first_guess"][key]
            L.append(f"| {NAMES[ds]} | {label} | {g['molecules']:,} | {g['first_guess_changed']} | {g['of_them_between_two_formulas']} | {g['of_them_within_one_formula']} |")
    L += ["", "A change within one formula is between a shortlisted candidate and one beyond the shortlist, whose terms are 0: the centring's constant "
          "moves the first and not the second (on GNPS timsTOF stress, two library hits of the same library cosine, which their scores order).", ""]
    # the external read
    L += ["## The external check (read once)", ""]
    if not ext:
        L += ["Not read yet.", ""]
    else:
        L += [f"{ext['date']}. {ext['form_read'][0].upper() + ext['form_read'][1:]}.", ""]
        if ext.get("datasets"):
            L += ["| dataset | " + " | ".join(EXTERNAL_STRATA.values()) + " |", "|---|" + "---|" * len(EXTERNAL_STRATA)]
            for ds, x in ext["datasets"].items():
                c = x["shipped_against_equal"]
                L.append(f"| {NAMES[ds]} | " + " | ".join(f"{fmt(c[s])} (n {c[s].get('n', 0)})" if s in c else "–" for s in EXTERNAL_STRATA) + " |")
            L += ["", "| dataset | molecules | first guess changed | between two formulas | within one formula |", "|---|---:|---:|---:|---:|"]
            for ds, x in ext["datasets"].items():
                g = x["first_guess"]
                L.append(f"| {NAMES[ds]} | {g['molecules']:,} | {g['first_guess_changed']} | {g['of_them_between_two_formulas']} | {g['of_them_within_one_formula']} |")
            L += ["", ("The key row's lower end is above −0.02: nothing in this read keeps the equal centring from a set proposed for submission."
                       if ext["key_row_lower_end_above_bar"] else f"The key row's lower end is **below** −0.02: {ext['consequence']}."), ""]
    # what was read
    L += ["## The runs read", "",
          "Every run is the ranking stage of this commit with the library on and the query's own twins hidden (`hide_twins.parquet`), the analogue search "
          "without the molecule's own reference spectra (`hide_noref.parquet`), the ranker's cosines from the caches, over the candidates of "
          f"`{rec['tree']}` (the same files as `build/evaluation_runs_sim67`, which the shipped fit read). `ranker-fragments-analogues` as shipped is "
          f"`<tree>/<dataset>/up_to_3_spectra/isomer_rank_{SHIPPED_RUN}` (the refactor check's run of the current code); the others are under `{rec['out']}`:", ""]
    for r, (sub, c) in RUNS.items():
        L.append(f"- `isomer_rank_{r}`: the {c} centring, weights `{sub}`")
    if rec.get("note"):
        L += ["", rec["note"]]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("weights", "run", "report", "external"))
    ap.add_argument("--tree", default=str(ROOT / "build" / "compare" / "new"), help="pipeline_readings.py's tree: candidates, hide files, the shipped set's runs")
    ap.add_argument("--spectra-runs", default=None, help="the tree holding each dataset's spectra step")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--cosines", default=None, help="the cosine caches, <dir>/<dataset>")
    ap.add_argument("--structures", default=None, help="the analogue term's fingerprints of the library molecules")
    ap.add_argument("--fits", default=str(OUT / "fits"), help="the per-molecule weights of the two fits, <dir>/<centring>/joint_frag|joint_ana/<dataset>.parquet")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--evaluation", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(DEVELOPMENT), choices=DEVELOPMENT)
    ap.add_argument("--configs", nargs="+", default=list(DEVELOPMENT_RUNS), choices=DEVELOPMENT_RUNS)
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--numba-cache", default=None)
    ap.add_argument("--code", default=str(ROOT), help="run, external: the checkout whose ranking stage runs (a copy of this one's source, so that "
                    "later edits cannot reach a run)")
    ap.add_argument("--note", default=None, help="report: a paragraph for the page's end")
    a = ap.parse_args()
    if a.action == "weights":
        write_equal_all(a)
    elif a.action == "run":
        for ds in a.datasets:
            for r in a.configs:
                run_one(r, ds, a)
    elif a.action == "report":
        cmd_report(a)
    else:
        cmd_external(a)


if __name__ == "__main__":
    main()
