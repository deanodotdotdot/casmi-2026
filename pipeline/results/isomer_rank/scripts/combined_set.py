"""The first set of weights with GLACIER's term and the fragment, loss and analogue terms together, read by the rule
pre-registered on 14 November 2026 (pipeline/docs/ranking-stage-decoupled.md, section 7a), which was written, with this
script, before any fit or reading of such a set. The script was tested on synthetic data only when it was written.

On 15 November 2026 the user decided that both candidates are submitted to the public board, which compares them
(section 7a, the note of that day). So `report` and `external` read both candidates; point 6's three conditions and point
7's forecast are written for each and gate nothing (ranker-glacier stays the default whatever they say); and the key
row's difference between the two candidates is recorded. `choose` is made as written, and its choice is recorded only.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_set.py weights --fits DIR --tree TREE [--out OUT]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_set.py run --candidate reuse|refit --tree TREE --spectra-runs RUNS \
      --reference R --cosines C --structures S --simulations DIR ... --simulation-cache DIR --glacier CKPT [--datasets ...] [--out OUT]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_set.py choose --tree TREE --evaluation E [--out OUT]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_set.py report --tree TREE --evaluation E [--out OUT]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_set.py external --tree TREE ... --evaluation E [--out OUT]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined_set.py board --reuse-score S --refit-score S [--submissions TEXT]

The two candidates (section 7a, point 3):
  reuse   the shipped sets ranker-glacier and ranker-fragments-analogues combined by name
          (`--weights ranker-glacier+ranker-fragments-analogues`): nothing is fitted, no number is written
  refit   f, l and an fitted around GLACIER's term (fit.py --fit fragments --glacier-runs), per molecule: on the
          development datasets those fitted without the molecule's fold (DIR/joint_ana/<dataset>.parquet), on the
          external check those fitted on every fold (OUT/weights/refit_all/<dataset>.parquet, written by `weights`). The
          same numbers fitted on every fold ship as the named set ranker-glacier-fragments-analogues (fit.py --refit-set)

Every run is the ranking stage with the library on and the query's own twins hidden (the board-like condition), the
analogue search without the molecule's own reference spectra, the ranker's cosines from the caches and GLACIER's
simulations from the stores and the cache, into OUT/<dataset>/isomer_rank_<candidate>/. ranker-glacier and
ranker-fragments-analogues as shipped are read from TREE/<dataset>/up_to_3_spectra/isomer_rank_ranker_glacier_twins_run
and isomer_rank_ranker_fragments_analogues_twins_run (refactor_check.py's runs of the current code).

weights   OUT/weights/refit_all/<dataset>.parquet: every molecule of each dataset's candidates, the refit's f, l, an
          fitted on every development fold (the fit's record), c, a, lambda, b and q as the fit wrote them, its centring
          and its pooling; no answer is read. Refused when the fit is not the rule's (fit.check_refit_record).
run       one candidate's runs on the development datasets (or --datasets); a run whose record is there is kept.
choose    point 4, once: on the molecules of Enveda natural products, TIMS Bench plant standards and Public natural
          products, folds 0 to 4, that neither model saw, pooled, refit (out of fold) against reuse, paired; refit only
          when the interval is above zero. Refuses a second choice. Since 15 November 2026 the choice decides nothing.
report    point 5 on the development datasets: each candidate against ranker-glacier, and ranker-fragments-analogues
          against it beside them, and refit against reuse, per dataset; and point 6 (b), Enveda natural products, for
          each candidate.
external  points 5 to 7, once, after `choose` and `report`: both candidates on CASMI 2022 transfer and CASMI 2017 (the
          four runs made first and every run checked; the record marks the read as started before any answer is read,
          and holds each dataset's readings as soon as they are read),
          each against ranker-glacier, and refit against reuse, on every molecule, the never-seen molecules and the key
          row; for each candidate the three conditions of point 6 (recorded, gating nothing) and the forecast of point 7
          (written whatever the conditions say); the key row's difference refit - reuse with 0.57 times it. Refuses a
          second read, and a read once started.
board     point 8, once, after the public board has scored the two submissions: each public score against
          ranker-glacier's 0.392 by the reading written before the submissions (0.03 or more above is a gain, 0.03 or
          more below a loss, otherwise not evidence either way), against its forecast and the forecast's range, and the
          board's difference between the two candidates against the 0.03 that tells them apart. It reads no run and no
          answer: the scores are typed from the board (pipeline/deploy/README.md, "Submissions").
Every run read is checked first (check_run: the library on with the query's own twins hidden, and the candidate's or
shipped set's weights, a refit's weights file unchanged since its run) and named in the record with its weights. Each
action writes the record (--record, default pipeline/results/isomer_rank/combined_set.json, the file the guards read
and the one to commit) and the page beside it.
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

from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import RESULTS  # noqa: E402
from pipeline.results.isomer_rank.scripts import equal_centring as EC  # noqa: E402

VIEW = EC.VIEW
DEVELOPMENT, EXTERNAL, NAMES = EC.DEVELOPMENT, EC.EXTERNAL, EC.NAMES
NATURAL_PRODUCTS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")  # point 4's datasets
REUSE = "ranker-glacier+ranker-fragments-analogues"  # point 3: the two shipped sets combined by name
REFIT_SET = "ranker-glacier-fragments-analogues"  # "refit" fitted on every fold, as a named set (fit.py --refit-set)
CANDIDATES = ("reuse", "refit")
SHIPPED = {"ranker-glacier": "ranker_glacier_twins_run", "ranker-fragments-analogues": "ranker_fragments_analogues_twins_run"}  # TREE's runs
OUT = ROOT / "build" / "combined_set"
BAR = -0.02
BOARD, FACTOR, NOISE = 0.392, 0.57, 0.03  # point 7 and 8: ranker-glacier's public score, the forecast's factor, the board's noise floor
DECISION = ("recorded only: by the user's decision of 15 November 2026 both candidates are submitted and the public board compares them; "
            "ranker-glacier stays the default (weights.DEFAULT) whatever these conditions say, and what becomes the default after the board is "
            "the user's decision")
RUNNER = EC.RUNNER
log = EC.log


# --------------------------------------------------------------------------------------------- the rule's arithmetic

def choose(refit_minus_reuse: dict) -> str:
    """Point 4: "refit" only when the interval of (refit - reuse) is above zero; otherwise "reuse"."""
    return "refit" if refit_minus_reuse.get("n") and refit_minus_reuse["interval"][0] > 0 else "reuse"


def verdict(key_row: dict, enveda: dict) -> dict:
    """Point 6's three conditions for one candidate: (a) the key row's lower end above -0.02, (b) Enveda natural
    products' lower end above -0.02, (c) the key row's difference above zero; what the rule as written would have done
    with them; and DECISION: since 15 November 2026 they are recorded and gate nothing."""
    a = bool(key_row["interval"][0] > BAR)
    b = bool(enveda["interval"][0] > BAR)
    c = bool(key_row["difference"] > 0)
    return {"a_key_row_lower_end_above_-0.02": a, "b_enveda_lower_end_above_-0.02": b, "c_key_row_difference_above_zero": c,
            "all_three_hold": a and b and c,
            "under_the_rule_as_written": ("kept as a named set, and a submission proposed to the user" if a and b and c else
                                          "ranker-glacier stays the default and nothing else changes"),
            "now": DECISION}


def forecast(key_row: dict) -> dict:
    """Point 7 for one candidate, whatever its conditions say: 0.392 + 0.57 x the key row's difference, its range from
    the interval's ends; and point 8's reading of the board, with the note of 15 November 2026 on the two candidates."""
    lo, hi = key_row["interval"]
    return {"forecast": round(BOARD + FACTOR * key_row["difference"], 4), "range": [round(BOARD + FACTOR * lo, 4), round(BOARD + FACTOR * hi, 4)],
            "rule": f"{BOARD} + {FACTOR} x the key row's difference (pipeline/docs/ranking-stage-decoupled.md, section 7a, point 7)",
            "weakness": f"{FACTOR} was fitted on three board moves, all of them changes of these same terms or weights; the two moves that brought "
                        "GLACIER's simulations in beat the row's forecast by 0.069 and 0.025 (pipeline/results/evaluation/board_moves/board_moves.md)",
            "reading_the_board": f"within {NOISE} of {BOARD} is not evidence either way; {BOARD + NOISE:.3f} or more is a gain; {BOARD - NOISE:.3f} or less a loss; "
                                 f"a board difference under {NOISE} between the two candidates does not tell them apart",
            "finals": "the user's decision; section 7a, point 8 proposes to keep ranker-glacier (0.392) in every case"}


def between(refit_minus_reuse: dict) -> dict:
    """The note of 15 November 2026: the key row's paired difference between the two candidates (refit - reuse) with
    its interval, and 0.57 times it, the board difference it would forecast between the two submissions."""
    d = refit_minus_reuse
    if not d.get("n"):
        return {"refit_minus_reuse": d}
    lo, hi = d["interval"]
    return {"refit_minus_reuse": d, "times_factor": round(FACTOR * d["difference"], 4), "range": [round(FACTOR * lo, 4), round(FACTOR * hi, 4)],
            "rule": f"{FACTOR} x the key row's difference (refit - reuse): the board difference between the two submissions it forecasts, with "
                    "point 7's weakness",
            "reading_the_board": f"a board difference under {NOISE} between the two candidates does not tell them apart"}


def board_reading(score: float, f: dict, key_row: dict) -> dict:
    """Point 8 for one candidate once the public board has scored it: the score against ranker-glacier's 0.392, read
    as written before the submission (0.03 or more above is a gain, 0.03 or more below a loss, otherwise not evidence
    either way); against the candidate's forecast `f` and its range; and the share of the key row's difference the
    board moved by, beside the forecast's factor."""
    move = round(score - BOARD, 4)
    lo, hi = f["range"]
    return {"public_score": score, "against_ranker_glacier": move,
            "reading": "a gain" if move >= NOISE else "a loss" if move <= -NOISE else f"within {NOISE} of {BOARD}: not evidence either way",
            "forecast": f["forecast"], "range": f["range"], "against_the_forecast": round(score - f["forecast"], 4), "inside_the_range": bool(lo <= score <= hi),
            "share_of_the_key_row_s_difference": round(move / key_row["difference"], 2) if key_row.get("difference") else None, "factor": FACTOR}


def board_between(scores: dict, b: dict) -> dict:
    """The board's difference between the two candidates (refit - reuse) beside the one forecast from the key row, read
    by the note of 15 November 2026: under 0.03 it does not tell them apart."""
    d = round(scores["refit"] - scores["reuse"], 4)
    return {"board": d, "forecast": b.get("times_factor"),
            "reading": (f"under {NOISE}: the board does not tell the two candidates apart" if abs(d) < NOISE else
                        f"{'refit' if d > 0 else 'reuse'} is higher by {NOISE} or more")}


def choice_molecules(pop: pd.DataFrame) -> np.ndarray:
    """Point 4's molecules of one natural-product dataset: folds 0 to 4, neither the ranker nor GLACIER saw them."""
    return (pop.fold.isin([str(k) for k in range(5)]) & ~pop.trained_on & ~pop.glacier_seen).to_numpy()


def pins(results=None) -> dict:
    """Point 3's pins for "refit" (fit.refit_pins, which the writer of the named set reads too): the centring step 4's
    criterion keeps for new fits (equal_centring.json) and the pooling of the ranker's cosine (capped only if
    pooling_cap.json's criterion kept the cap); c the shipped ranker-glacier set's."""
    from pipeline.isomer_rank.fit import refit_pins
    return refit_pins(results)


def expected_weights(label: str, ds: str, a) -> dict:
    """What the run read under `label` must have run with: a candidate's weights (reuse: the combined name; refit: its
    weights file), or a shipped set's name."""
    if label == "reuse":
        return {"set": REUSE}
    if label == "refit":
        return {"file": weights_of("refit", ds, a)}
    return {"set": label}


def check_run(path: Path, expect: dict, refit_pins: dict | None = None) -> dict:
    """Refuse a run that is not what the rule reads, and describe it for the record: the library on with the query's
    own twins hidden (hide_twins.parquet), the expected weights (a set's name; or a weights file whose SHA-256 is still
    the run's, so a run of earlier weights is not read; for "refit" also the centring and pooling of point 3)."""
    p = Path(path) / "record.json"
    if not p.exists():
        raise SystemExit(f"{path}: no run there (record.json)")
    rec = json.loads(p.read_text())
    c, i = rec["config"], rec["input"]
    if i.get("reference") is None or Path((i.get("hide") or {}).get("path") or "").name != "hide_twins.parquet":
        raise SystemExit(f"{path}: not a run with the library on and the query's own twins hidden (hide_twins.parquet)")
    w = c.get("weights") or {}
    if "set" in expect:
        if c.get("weights_set") != expect["set"] or w.get("per_molecule"):
            raise SystemExit(f"{path}: a run of {c.get('weights_set')!r}, not of {expect['set']!r}")
        out = {"path": str(path), "set": expect["set"]}
    else:
        f = Path(expect["file"])
        if not w.get("per_molecule") or Path(w.get("path") or "").resolve() != f.resolve() or w.get("sha256") != sha256(f):
            raise SystemExit(f"{path}: not a run of the weights file {f} as it is now (its record: {w.get('path')}, {w.get('sha256')})")
        conf = c.get("configuration") or {}
        if refit_pins is not None and (conf.get("centring") != refit_pins["centring"] or (conf.get("pooling") or "weighted-mean") != refit_pins["pooling"]):
            raise SystemExit(f"{path}: the centring {conf.get('centring')!r} and pooling {conf.get('pooling')!r} are not point 3's "
                             f"({refit_pins['centring']!r}, {refit_pins['pooling']!r})")
        out = {"path": str(path), "weights_file": str(f), "weights_sha256": w["sha256"]}
    return {**out, "git_commit": rec.get("git_commit")}


# --------------------------------------------------------------------------------------------------------- runs

def weights_of(candidate: str, ds: str, a):
    if candidate == "reuse":
        return REUSE
    return str((Path(a.out) / "weights" / "refit_all" if ds in EXTERNAL else Path(a.fits) / "joint_ana") / f"{ds}.parquet")


def run_one(candidate: str, ds: str, a) -> float:
    out = Path(a.out) / ds / f"isomer_rank_{candidate}"
    if (out / "record.json").exists():
        log(f"{out}: there")
        return 0.0
    tree = Path(a.tree) / ds / VIEW
    kw = {"candidates": str(tree / "formula_to_isomer"), "spectra": str(Path(a.spectra_runs) / ds / VIEW / "spectra"), "out": str(out),
          "reference": a.reference, "hide": str(tree / "hide_twins.parquet"), "weights": weights_of(candidate, ds, a),
          "cosines": str(Path(a.cosines) / ds), "threads": a.processes, "processes": a.processes, "analogue_reference": a.reference,
          "analogue_hide": str(tree / "hide_noref.parquet"), "structures": a.structures, "simulations": a.simulations,
          "simulation_cache": a.simulation_cache, "glacier": a.glacier}
    env = {**os.environ, "NUMBA_CACHE_DIR": str(Path(a.numba_cache).resolve())} if a.numba_cache else None
    t = time.time()
    r = subprocess.run([sys.executable, "-I", "-B", "-c", RUNNER, str(Path(a.code).resolve()), json.dumps(kw)], env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{out}: the stage failed\n{r.stderr[-4000:]}")
    log(f"{out}: {time.time() - t:.0f} s")
    return round(time.time() - t, 1)


def write_refit_all(a) -> None:
    from pipeline.isomer_rank.fit import check_refit_record
    rec = json.loads(Path(a.fit_record).read_text())
    check_refit_record(rec, a.fit_record)  # the fit around GLACIER's term of ranker-fragments-analogues alone, with point 3's pins
    full = rec["sets"]["ranker-fragments-analogues"]["all"]
    one = pd.read_parquet(Path(a.fits) / "joint_ana" / f"{DEVELOPMENT[0]}.parquet").iloc[0]
    out = Path(a.out) / "weights" / "refit_all"
    out.mkdir(parents=True, exist_ok=True)
    for ds in EXTERNAL:
        ids = sorted(pq.read_table(Path(a.tree) / ds / VIEW / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
        pd.DataFrame({"molecule_id": ids, "fold": -1, **{k: one[k] for k in ("a", "lambda", "q", "b", "c")}, "f": full["f"], "l": full["l"], "an": full["an"],
                      "centring": rec["centring"], "pooling": rec.get("pooling") or "weighted-mean"}).to_parquet(out / f"{ds}.parquet", index=False)
    log(f"wrote {out}: f {full['f']}, l {full['l']}, an {full['an']}, the {rec['centring']} centring, the pooling {rec.get('pooling')}")


# -------------------------------------------------------------------------------------------------------- reading

def population(ds: str, evaluation) -> pd.DataFrame:
    from pipeline.evaluation import catalog
    pop = EC.population(ds, evaluation)
    p = catalog.population(ds, **({} if evaluation is None else {"root": evaluation}))
    p = p[p.in_primary_denominator].set_index("case_id")
    pop["glacier_seen"] = p.in_massspecgym_any_split.reindex(pop.index).fillna(False).astype(bool)
    return pop


def reciprocal_ranks(ds: str, runs: dict, a) -> tuple[pd.DataFrame, dict, dict, dict]:
    """The board-like reciprocal rank and the first guess per molecule of each run ({label: path}), each run checked
    first (check_run) and described for the record."""
    read = {name: check_run(path, expected_weights(name, ds, a), pins() if name == "refit" else None) for name, path in runs.items()}
    pop = population(ds, a.evaluation)
    rr, firsts = {}, {}
    for name, path in runs.items():
        t, f = EC.first_rows(path)
        rr[name], firsts[name] = EC.board_like(t, pop), f
    return pop, rr, firsts, read


def runs_of(ds: str, a) -> dict:
    """The runs read on one dataset: both candidates' (OUT) and the two shipped sets' (TREE)."""
    return {**{c: Path(a.out) / ds / f"isomer_rank_{c}" for c in CANDIDATES}, **{k: Path(a.tree) / ds / VIEW / f"isomer_rank_{v}" for k, v in SHIPPED.items()}}


def against(label: str) -> str:
    return f"{label.replace('-', '_')}_against_ranker_glacier"


def readings(rr: dict, firsts: dict, sel: dict, ids) -> dict:
    """Point 5 on one dataset: each candidate and ranker-fragments-analogues against ranker-glacier, refit against reuse
    (each paired by molecule on every stratum of `sel`), and the first guesses each candidate changes."""
    out = {against(x): EC.compare(rr, sel, "ranker-glacier", x) for x in (*CANDIDATES, "ranker-fragments-analogues")}
    out["refit_against_reuse"] = EC.compare(rr, sel, "reuse", "refit")
    out["first_guess"] = {c: EC.first_guess_changes(firsts, "ranker-glacier", c, ids) for c in CANDIDATES}
    return out


def load(a) -> dict:
    p = Path(a.record)
    return json.loads(p.read_text()) if p.exists() else {"what": "the first set with GLACIER's term and the fragment, loss and analogue terms together, "
                                                                 "by the rule of pipeline/docs/ranking-stage-decoupled.md, section 7a",
                                                         "reuse": REUSE, "refit_as_a_named_set": REFIT_SET}


def save(a, rec: dict, page: bool = True) -> None:
    """The record, then (unless `page` is False) the page from it: a failure of the page writer leaves the record
    written."""
    p = Path(a.record)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    if page:
        p.with_suffix(".md").write_text(markdown(rec))
    log(f"wrote {p}" + ("" if page else " (the record only)"))


def cmd_choose(a) -> None:
    rec = load(a)
    if "choice" in rec:
        raise SystemExit(f"{a.record} already holds the choice ({rec['choice']['chosen']}): it is made once")
    base, new = [], []
    counts, runs_read = {}, {}
    for ds in NATURAL_PRODUCTS:
        runs = {c: Path(a.out) / ds / f"isomer_rank_{c}" for c in CANDIDATES}
        pop, rr, _, runs_read[ds] = reciprocal_ranks(ds, runs, a)
        m = choice_molecules(pop)
        counts[ds] = int(m.sum())
        base.append(rr["reuse"].to_numpy()[m])
        new.append(rr["refit"].to_numpy()[m])
    d = EC.paired(np.concatenate(base), np.concatenate(new))
    rec["choice"] = {"molecules": counts, "refit_minus_reuse": d, "chosen": choose(d), "date": datetime.date.today().isoformat(), "git_commit": git_commit(),
                     "rule": "refit only when the interval of (refit - reuse) is above zero; otherwise reuse (section 7a, point 4)", "runs_read": runs_read}
    save(a, rec)


def cmd_report(a) -> None:
    rec = load(a)
    if "choice" not in rec:
        raise SystemExit("run `choose` first")
    if "external" in rec or "external_read_started" in rec:
        raise SystemExit(f"{a.record} already holds the external read: point 6 (b) was read before it, and is not read again")
    rec["development"] = {"candidates": list(CANDIDATES), "datasets": {}, "runs_read": {}, "date": datetime.date.today().isoformat(), "git_commit": git_commit()}
    for ds in DEVELOPMENT:
        pop, rr, firsts, rec["development"]["runs_read"][ds] = reciprocal_ranks(ds, runs_of(ds, a), a)
        rec["development"]["datasets"][ds] = readings(rr, firsts, EC.strata(pop, development=True), pop.index)
    enveda = rec["development"]["datasets"]["enveda_natural_products"]
    rec["development"]["b_enveda"] = {c: enveda[against(c)]["every"] for c in CANDIDATES}
    save(a, rec)


def cmd_external(a) -> None:
    rec = load(a)
    if "choice" not in rec or "development" not in rec:
        raise SystemExit("run `choose` and `report` first: the external check is read after them")
    if "external" in rec or "external_read_started" in rec:
        raise SystemExit(f"{a.record} already holds the external read (or its start): it is read once")
    if set(rec["development"].get("candidates") or ()) != set(CANDIDATES):
        raise SystemExit("the development report reads one candidate only (written before 15 November 2026): run `report` again first")
    missing = [w for w in (weights_of("refit", ds, a) for ds in EXTERNAL) if not Path(w).exists()]
    if missing:
        raise SystemExit(f"run `weights` first: no weights file {missing}")
    runs = {ds: runs_of(ds, a) for ds in EXTERNAL}
    for ds in EXTERNAL:  # the four runs first, and every run checked: a failure stops the action before any answer is read
        for c in CANDIDATES:
            run_one(c, ds, a)
    for ds in EXTERNAL:
        for label, path in runs[ds].items():
            check_run(path, expected_weights(label, ds, a), pins() if label == "refit" else None)
    rec["external_read_started"] = datetime.datetime.now().isoformat(timespec="seconds")
    save(a, rec)  # from here on the external check counts as read, whatever happens next
    rec["external"] = {"candidates": list(CANDIDATES), "datasets": {}, "runs_read": {}, "date": datetime.date.today().isoformat(), "git_commit": git_commit()}
    for ds in EXTERNAL:
        pop, rr, firsts, rec["external"]["runs_read"][ds] = reciprocal_ranks(ds, runs[ds], a)
        rec["external"]["datasets"][ds] = readings(rr, firsts, EC.strata(pop, development=False), pop.index)
        save(a, rec, page=False)  # each dataset's readings kept (the record only) as soon as they are read: a later failure cannot lose them
    x = rec["external"]["datasets"]["casmi2022_transfer"]
    rec["verdict"] = {c: verdict(x[against(c)]["key_row"], rec["development"]["b_enveda"][c]) for c in CANDIDATES}
    rec["forecast"] = {c: forecast(x[against(c)]["key_row"]) for c in CANDIDATES}
    rec["between_the_candidates"] = between(x["refit_against_reuse"]["key_row"])
    save(a, rec)


def cmd_board(a) -> None:
    rec = load(a)
    if "forecast" not in rec or "between_the_candidates" not in rec:
        raise SystemExit("run `external` first: the board is read against the forecasts written before the submissions")
    if "board" in rec:
        raise SystemExit(f"{a.record} already holds the board's scores: they are recorded once")
    scores = {"reuse": getattr(a, "reuse_score", None), "refit": getattr(a, "refit_score", None)}
    if None in scores.values():
        raise SystemExit("board: give --reuse-score and --refit-score, the public scores of the two submissions")
    x = rec["external"]["datasets"]["casmi2022_transfer"]
    rec["board"] = {"ranker_glacier": BOARD, "candidates": {c: board_reading(scores[c], rec["forecast"][c], x[against(c)]["key_row"]) for c in CANDIDATES},
                    "refit_minus_reuse": board_between(scores, rec["between_the_candidates"]),
                    "submissions": getattr(a, "submissions", None) or "pipeline/deploy/README.md, \"Submissions\"", "date": datetime.date.today().isoformat()}
    save(a, rec)


# ----------------------------------------------------------------------------------------------------------- page

LABELS = {"reuse": f"reuse (`{REUSE}`)", "refit": f"refit (`{REFIT_SET}`)"}


def markdown(rec: dict) -> str:
    fmt = EC.fmt
    L = ["# GLACIER's term and the fragment terms together: the rule's reading", "",
         "By the rule of [ranking-stage-decoupled.md](../../docs/ranking-stage-decoupled.md), section 7a, pre-registered on 14 November 2026 with this "
         "script. Board-like MRR@25 (the library rule, the query's own twins hidden), paired by molecule [95 % interval from 2,000 resamples, seed 0].", "",
         "The two candidates: **reuse** runs the shipped sets `ranker-glacier` and `ranker-fragments-analogues` combined by name "
         f"(`{REUSE}`; nothing fitted); **refit** has f, l and an fitted around GLACIER's term, read out of fold on the development datasets and with the "
         f"weights fitted on every development fold on the external check, the numbers of the named set `{REFIT_SET}`.", "",
         "*The user's decision of 15 November 2026:* both candidates are submitted to the public board, which compares them. Point 4's choice and point 6's "
         "three conditions are recorded and decide nothing; the forecast of point 7 is written for each candidate; `ranker-glacier` stays the default.", ""]
    if rec.get("verdict"):
        L += ["## The conditions of point 6, the forecasts of point 7 (recorded, gating nothing)", "",
              "| candidate | (a) key row's lower end above −0.02 | (b) Enveda natural products' lower end above −0.02 | (c) key row's difference above zero "
              "| all three | the forecast (range) |", "|---|---|---|---|---|---|"]
        for c in CANDIDATES:
            v, f = rec["verdict"][c], rec["forecast"][c]
            L.append(f"| {LABELS[c]} | {v['a_key_row_lower_end_above_-0.02']} | {v['b_enveda_lower_end_above_-0.02']} | {v['c_key_row_difference_above_zero']} "
                     f"| {v['all_three_hold']} | {f['forecast']:.3f} ({f['range'][0]:.3f} to {f['range'][1]:.3f}) |")
        f = rec["forecast"][CANDIDATES[0]]
        L += ["", f"The forecast: {f['rule']}. Its weakness: {f['weakness']}. Reading the board: {f['reading_the_board']}. Finals: {f['finals']}.", ""]
        b = rec.get("between_the_candidates") or {}
        if b.get("times_factor") is not None:
            L += [f"**Between the candidates** (the key row, refit − reuse): {fmt(b['refit_minus_reuse'])} (n {b['refit_minus_reuse']['n']}); "
                  f"0.57 × it: {b['times_factor']:+.3f} ({b['range'][0]:+.3f} to {b['range'][1]:+.3f}). {b['reading_the_board'][0].upper() + b['reading_the_board'][1:]}.", ""]
    if rec.get("board"):
        g = rec["board"]
        L += [f"## The public board (point 8; recorded {g['date']})", "",
              f"The submissions: {g['submissions']}. `ranker-glacier` scored {g['ranker_glacier']}.", "",
              "| candidate | public score | against `ranker-glacier` | the reading written before the submission | the forecast (range) | score − forecast "
              "| inside the range | the board's move over the key row's difference (the forecast's factor) |", "|---|---:|---:|---|---|---:|---|---:|"]
        for c in CANDIDATES:
            r = g["candidates"][c]
            share = "–" if r["share_of_the_key_row_s_difference"] is None else f"{r['share_of_the_key_row_s_difference']:.2f} ({r['factor']})"
            L.append(f"| {LABELS[c]} | {r['public_score']:.3f} | {r['against_ranker_glacier']:+.3f} | {r['reading']} | {r['forecast']:.3f} "
                     f"({r['range'][0]:.3f} to {r['range'][1]:.3f}) | {r['against_the_forecast']:+.3f} | {r['inside_the_range']} | {share} |")
        d = g["refit_minus_reuse"]
        L += ["", f"**Between the candidates on the board** (refit − reuse): {d['board']:+.3f}" + ("" if d["forecast"] is None else f", forecast {d['forecast']:+.3f}")
              + f". {d['reading'][0].upper() + d['reading'][1:]}.", ""]
    if rec.get("choice"):
        c = rec["choice"]
        L += ["## The choice (point 4; recorded, deciding nothing since 15 November 2026)", "",
              f"{c['date']}. Molecules: " + ", ".join(f"{NAMES[d]} {n}" for d, n in c["molecules"].items())
              + f". Refit − reuse: {fmt(c['refit_minus_reuse'])}. The rule would have chosen: **{c['chosen']}**.", ""]
    for part, title, strata in (("development", "## The development datasets (point 5)", EC.STRATA), ("external", "## The external check (read once)", EC.EXTERNAL_STRATA)):
        if part not in rec:
            continue
        L += [title, "", "| dataset | comparison | " + " | ".join(strata.values()) + " |", "|---|---|" + "---|" * len(strata)]
        for ds, x in rec[part]["datasets"].items():
            for key, label in ((against("reuse"), "`ranker-glacier` → reuse"), (against("refit"), "`ranker-glacier` → refit"),
                               (against("ranker-fragments-analogues"), "`ranker-glacier` → `ranker-fragments-analogues`"), ("refit_against_reuse", "reuse → refit")):
                L.append(f"| {NAMES[ds]} | {label} | " + " | ".join(f"{fmt(x[key][s])} (n {x[key][s].get('n', 0)})" if s in x[key] else "–" for s in strata) + " |")
        L += ["", "| dataset | candidate | molecules | first guess changed against `ranker-glacier` | between two formulas | within one formula |",
              "|---|---|---:|---:|---:|---:|"]
        for ds, x in rec[part]["datasets"].items():
            for c in CANDIDATES:
                g = x["first_guess"][c]
                L.append(f"| {NAMES[ds]} | {c} | {g['molecules']:,} | {g['first_guess_changed']} | {g['of_them_between_two_formulas']} | {g['of_them_within_one_formula']} |")
        if part == "development":
            L += ["", "Point 6 (b), Enveda natural products, every molecule of folds 0 to 4: " + "; ".join(
                f"{c} {fmt(rec['development']['b_enveda'][c])}" for c in CANDIDATES) + "."]
        L.append("")
    read = [(part, ds, label, r) for part, x in (("choice", rec.get("choice")), ("development", rec.get("development")), ("external", rec.get("external")))
            if x for ds, runs in (x.get("runs_read") or {}).items() for label, r in runs.items()]
    if read:
        L += ["## The runs read", "", "Each checked before it was read: the library on with the query's own twins hidden, and the weights named here.", ""]
        L += [f"- {part}, {NAMES[ds]}, {label}: `{r['path']}` (" + (f"the set `{r['set']}`" if "set" in r else f"the weights file `{r['weights_file']}`, "
              f"SHA-256 {r['weights_sha256'][:12]}") + ")" for part, ds, label, r in read]
        L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("weights", "run", "choose", "report", "external", "board"))
    ap.add_argument("--candidate", choices=CANDIDATES, help="run: the candidate whose runs are made")
    ap.add_argument("--tree", default=str(ROOT / "build" / "compare" / "new"), help="pipeline_readings.py's tree: candidates, hide files, the shipped sets' runs")
    ap.add_argument("--spectra-runs", default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--cosines", default=None)
    ap.add_argument("--structures", default=None)
    ap.add_argument("--simulations", nargs="*", default=None)
    ap.add_argument("--simulation-cache", default=None)
    ap.add_argument("--glacier", default=None)
    ap.add_argument("--fits", default=str(OUT / "fits" / "refit"), help="the refit's per-molecule weights (fit.py --weights-out)")
    ap.add_argument("--fit-record", default=None, help="weights: the refit's record (fit.py --record)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--record", default=str(RESULTS / "combined_set.json"), help="the record, which the guards read (default: the committed one)")
    ap.add_argument("--evaluation", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(DEVELOPMENT), choices=DEVELOPMENT)
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--numba-cache", default=None)
    ap.add_argument("--code", default=str(ROOT))
    ap.add_argument("--reuse-score", type=float, default=None, help="board: the public score of the submission of reuse")
    ap.add_argument("--refit-score", type=float, default=None, help="board: the public score of the submission of refit")
    ap.add_argument("--submissions", default=None, help="board: what was submitted (date, notebooks, commit), kept in the record")
    a = ap.parse_args()
    if a.action == "weights":
        write_refit_all(a)
    elif a.action == "run":
        if a.candidate is None:
            raise SystemExit("run: name the --candidate")
        for ds in a.datasets:
            run_one(a.candidate, ds, a)
    elif a.action == "choose":
        cmd_choose(a)
    elif a.action == "report":
        cmd_report(a)
    elif a.action == "external":
        cmd_external(a)
    else:
        cmd_board(a)


if __name__ == "__main__":
    main()
