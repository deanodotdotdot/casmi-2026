"""The cap on the ranker's pooled cosine for molecules that have only weak-adduct spectra, measured on its own (14
November 2026), by the criterion fixed before any run (CRITERION, copied word for word into the record and the page).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/pooling_cap.py run --tree TREE --spectra-runs RUNS --reference R --cosines C \
      --structures S --simulations DIR ... --simulation-cache DIR --glacier CKPT [--datasets ...] [--configs ...] [--code DIR] [--out OUT]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/pooling_cap.py report --tree TREE --cosines C --evaluation E [--test-spectra DIR]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/pooling_cap.py external --tree TREE ... --evaluation E

The pooled cosine (pipeline/isomer_rank/scorers.py, POOLINGS): a molecule's cosine is the mean of its spectra's cosines
weighted by adduct (contrastive.ADDUCT_WEIGHTS: [M+H]+ and [M-H]- 1, [M+Na]+ 0.2, ...) and divided by the weights'
sum (`weighted-mean`, as every shipped set was fitted and scored). With the cap (`capped`) it is divided by the larger of
the sum and 1: a molecule with an [M+H]+ or [M-H]- spectrum is unchanged, one with a single [M+Na]+ spectrum keeps a
fifth. No weight changes and nothing is fitted; the shortlist reads the same capped cosine.

Every run is the ranking stage with the library on and the query's own twins hidden (board-like), the ranker's cosines
from the caches (which hold every (candidate, spectrum) cosine, so the cap is pooled from them), GLACIER's simulations
from the stores and the cache, the analogue search without the molecule's own reference spectra:

  ranker_glacier_capped               ranker-glacier with the cap (stage.py --pooling capped), every weight held
  ranker_capped                       ranker with the cap
  ranker_fragments_analogues_capped   ranker-fragments-analogues with the cap

each against the same set as shipped, read from TREE/<dataset>/up_to_3_spectra/isomer_rank_<the refactor check's run>.

run       the runs on the development datasets (or --datasets), into OUT/<dataset>/isomer_rank_<run>/; a run there is kept.
report    the criterion and the readings beside it (development datasets only), the molecules the cap touches (from the
          caches' spectra: the used spectra's weights summing to less than 1), and those of the public test file
          (--test-spectra: the spectra step's output of data/competition/test.parquet). Writes
          pipeline/results/isomer_rank/pooling_cap.json and .md.
external  once, only when the criterion holds: ranker_glacier_capped on CASMI 2022 transfer and CASMI 2017 against
          ranker-glacier as shipped. Refuses before `report`, when the criterion failed, and a second time.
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
from pipeline.results.isomer_rank.scripts import equal_centring as EC  # noqa: E402

VIEW = EC.VIEW
DEVELOPMENT, EXTERNAL, NAMES = EC.DEVELOPMENT, EC.EXTERNAL, EC.NAMES
NATURAL_PRODUCTS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
OUT = ROOT / "build" / "cap"
NAME = "pooling_cap"
RUNS = {"ranker_glacier_capped": "ranker-glacier", "ranker_capped": "ranker", "ranker_fragments_analogues_capped": "ranker-fragments-analogues"}
SHIPPED = {"ranker-glacier": "ranker_glacier_twins_run", "ranker": "ranker_twins", "ranker-fragments-analogues": "ranker_fragments_analogues_twins_run"}
SODIUM_POTASSIUM = {"[M+Na]+", "[M+K]+"}
BAR = -0.02
CRITERION = (
    "> The cap is used in every set of weights built or fitted from now on when both of these hold. The reading is board-like MRR@25 (the "
    "library rule, the query's own twins hidden), on molecules the ranker never saw, paired by molecule, with a 95 % interval from 2,000 bootstrap "
    "resamples (seed 0). The comparison is `ranker-glacier` with the cap against `ranker-glacier` as shipped. Every weight is held. Nothing is "
    "fitted.\n>\n"
    "> (a) Over the never-seen molecules of Enveda natural products, TIMS Bench plant standards and Public natural products together, the "
    "difference is above zero.\n"
    "> (b) On Enveda natural products and on Public natural products, each alone, the lower end of the interval is above −0.02.\n>\n"
    "> If (a) or (b) fails, the pooling stays as scored, and the result is reported.\n>\n"
    "> If both hold, the cap is read once on CASMI 2022 transfer and CASMI 2017: `ranker-glacier` with the cap against `ranker-glacier` as "
    "shipped, paired, on every molecule and on the key row. This read chooses nothing. If the key row's lower end is below −0.02, the cap is not "
    "used in a set proposed for submission until the user decides.")
log = EC.log


# ---------------------------------------------------------------------------------------------------------- runs

def run_one(run: str, ds: str, a) -> float:
    out = Path(a.out) / ds / f"isomer_rank_{run}"
    if (out / "record.json").exists():
        log(f"{out}: there")
        return 0.0
    tree = Path(a.tree) / ds / VIEW
    name = RUNS[run]
    kw = {"candidates": str(tree / "formula_to_isomer"), "spectra": str(Path(a.spectra_runs) / ds / VIEW / "spectra"), "out": str(out),
          "reference": a.reference, "hide": str(tree / "hide_twins.parquet"), "weights": name, "cosines": str(Path(a.cosines) / ds),
          "threads": a.processes, "processes": a.processes, "pooling": "capped", "simulations": a.simulations, "simulation_cache": a.simulation_cache,
          "glacier": a.glacier}
    if name == "ranker-fragments-analogues":
        kw.update({"analogue_reference": a.reference, "analogue_hide": str(tree / "hide_noref.parquet"), "structures": a.structures})
    env = {**os.environ, "NUMBA_CACHE_DIR": str(Path(a.numba_cache).resolve())} if a.numba_cache else None
    t = time.time()
    r = subprocess.run([sys.executable, "-I", "-B", "-c", EC.RUNNER, str(Path(a.code).resolve()), json.dumps(kw)], env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{out}: the stage failed\n{r.stderr[-4000:]}")
    log(f"{out}: {time.time() - t:.0f} s")
    return round(time.time() - t, 1)


# ------------------------------------------------------------------------------------- the molecules the cap touches

def weight_sums(spectra: pd.DataFrame, finite: np.ndarray | None = None) -> pd.DataFrame:
    """Per molecule of a spectra table (molecule_id, adduct, n_peaks; in molecule order), over the spectra its cosine is
    read over (contrastive.used_spectra: with peaks, all when none has one; a finite embedding): the sum of their adduct
    weights, whether one of them weighs 1 or more, and whether they are all [M+Na]+ or [M+K]+."""
    from pipeline.isomer_rank.contrastive import adduct_weights, used_spectra
    w = adduct_weights(spectra.adduct.tolist())
    has_peaks = spectra.n_peaks.to_numpy() > 0
    finite = np.ones(len(spectra), bool) if finite is None else np.asarray(finite, bool)
    rows = []
    ids = spectra.molecule_id.to_numpy(object)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]]) if len(ids) else np.zeros(0, np.int64)
    for lo, hi in zip(starts, np.r_[starts[1:], len(ids)]):
        u = used_spectra(has_peaks[lo:hi], finite[lo:hi])
        ws, ads = w[lo:hi][u], spectra.adduct.to_numpy(object)[lo:hi][u]
        rows.append({"molecule_id": ids[lo], "spectra_used": int(u.sum()), "weight_sum": float(ws.sum(dtype=np.float32)), "has_weight_1": bool((ws >= 1).any()),
                     "sodium_potassium_only": bool(len(ads) and set(ads) <= SODIUM_POTASSIUM)})
    d = pd.DataFrame(rows).set_index("molecule_id") if rows else pd.DataFrame(columns=["spectra_used", "weight_sum", "has_weight_1", "sodium_potassium_only"])
    d["touched"] = (d.spectra_used > 0) & (d.weight_sum < 1)
    d["kind"] = np.where(~d.touched, "", np.where(d.sodium_potassium_only, "only [M+Na]+ or [M+K]+", "only other weak adducts"))
    d["full_strength_without_weight_1"] = (d.spectra_used > 0) & (d.weight_sum >= 1) & ~d.has_weight_1
    return d


def cache_sums(cache_dir: Path) -> pd.DataFrame:
    from pipeline.isomer_rank.cosine_cache import Cache
    c = Cache(cache_dir)
    return weight_sums(c.spectra, c.finite)


def test_file_sums(test_spectra: Path) -> dict:
    """The public test file's molecules the cap would touch, from its cleaned spectra (the spectra step's output), read as
    the ranker reads them (stage.read_spectra with the ranker's columns: a known adduct, a usable precursor)."""
    from pipeline.isomer_rank.stage import read_spectra
    from pipeline.spectra import resolve
    path = resolve(test_spectra)
    ids = sorted(set(pq.read_table(path, columns=["molecule_id"]).column(0).to_pylist()))
    sp = read_spectra(path, ids, ranker_columns=True)
    t = pd.DataFrame({"molecule_id": np.array(ids, object)[sp["mol"]], "adduct": sp["adduct"], "n_peaks": np.diff(sp["off"])})
    t = t.sort_values("molecule_id", kind="stable")
    d = weight_sums(t)
    return {"file": str(path), "molecules": len(ids), "molecules_with_a_spectrum_read": int((d.spectra_used > 0).sum()), "touched": int(d.touched.sum()),
            "by_kind": {k: int((d.kind == k).sum()) for k in ("only [M+Na]+ or [M+K]+", "only other weak adducts")},
            "full_strength_without_weight_1": int(d.full_strength_without_weight_1.sum())}


def touched_counts(d: pd.DataFrame, pop: pd.DataFrame) -> dict:
    d = d.reindex(pop.index)
    out = {}
    for label, sel in (("every molecule (folds 0 to 4)", pop.fold.isin([str(k) for k in range(5)])),
                       ("the ranker never saw (folds 0 to 4)", pop.fold.isin([str(k) for k in range(5)]) & ~pop.trained_on)):
        x = d[sel.to_numpy()]
        out[label] = {"molecules": int(len(x)), "touched": int(x.touched.fillna(False).sum()),
                      **{k: int((x.kind == k).sum()) for k in ("only [M+Na]+ or [M+K]+", "only other weak adducts")},
                      "full_strength_without_weight_1": int(x.full_strength_without_weight_1.fillna(False).sum())}
    return out


# -------------------------------------------------------------------------------------------------------- reading

def read(ds: str, a, runs: dict, development: bool) -> dict:
    x = EC.read_dataset(ds, runs, a, development=development)
    sums = cache_sums(Path(a.cosines) / ds)
    x["sums"] = sums.reindex(x["pop"].index)
    return x


def touched_strata(x: dict, development: bool) -> dict:
    pop, s = x["pop"], x["sums"]
    fold = pop.fold.isin([str(k) for k in range(5)]).to_numpy() if development else np.ones(len(pop), bool)
    touched = s.touched.fillna(False).to_numpy(bool)
    out = {"touched": fold & touched, "touched_never_seen": fold & touched & ~pop.trained_on.to_numpy()}
    for k, tag in (("only [M+Na]+ or [M+K]+", "sodium_potassium"), ("only other weak adducts", "other_weak")):
        out[f"touched_never_seen_{tag}"] = out["touched_never_seen"] & (s.kind == k).to_numpy()
    return out


TOUCHED_STRATA = {"touched": "the cap touches (folds 0 to 4)", "touched_never_seen": "touched, the ranker never saw",
                  "touched_never_seen_sodium_potassium": "… only [M+Na]+ or [M+K]+", "touched_never_seen_other_weak": "… only other weak adducts"}


def cmd_report(a) -> None:
    t0 = time.time()
    rec = {"what": "the cap on the ranker's pooled cosine (pipeline/results/isomer_rank/scripts/pooling_cap.py)", "date": datetime.date.today().isoformat(),
           "git_commit": git_commit(), "criterion": CRITERION,
           "reading": "board-like MRR@25: the library rule with the query's own twins hidden, the place of the first accepted answer among the 100 kept, its "
                      "reciprocal up to 25, 0 for an answer not reachable; paired by molecule, 2,000 bootstrap resamples (seed 0)",
           "tree": str(a.tree), "out": str(a.out), "development": {}, "runs_read": {}}
    never = {}
    for ds in DEVELOPMENT:
        runs = {**{r: Path(a.out) / ds / f"isomer_rank_{r}" for r in RUNS}, **{k: Path(a.tree) / ds / VIEW / f"isomer_rank_{v}" for k, v in SHIPPED.items()}}
        x = read(ds, a, runs, development=True)
        rec["runs_read"][ds] = x["read"]
        sel = x["sel"]
        ts = touched_strata(x, development=True)
        rec["development"][ds] = {
            "molecules": {s: int(m.sum()) for s, m in {**sel, **ts}.items()},
            "touched": touched_counts(x["sums"], x["pop"]),
            **{f"{RUNS[r]}": EC.compare(x["rr"], {**sel, **ts}, RUNS[r], r) for r in RUNS},
            "first_guess": {RUNS[r]: EC.first_guess_changes(x["firsts"], RUNS[r], r, x["pop"].index) for r in RUNS}}
        m = sel["never_seen"]
        never[ds] = (x["rr"]["ranker-glacier"].to_numpy()[m], x["rr"]["ranker_glacier_capped"].to_numpy()[m])
        log(f"{ds}: read ({time.time() - t0:.0f} s)")
    pooled = EC.paired(np.concatenate([never[d][0] for d in NATURAL_PRODUCTS]), np.concatenate([never[d][1] for d in NATURAL_PRODUCTS]))
    env, pub = (rec["development"][d]["ranker-glacier"]["never_seen"] for d in ("enveda_natural_products", "public_natural_products"))
    holds = {"a": bool(pooled.get("n") and pooled["difference"] > 0), "b_enveda": bool(env["interval"][0] > BAR), "b_public": bool(pub["interval"][0] > BAR)}
    rec["verdict"] = {"a_natural_products_together": {**pooled, "holds": holds["a"]}, "b_enveda_natural_products": {**env, "holds": holds["b_enveda"]},
                      "b_public_natural_products": {**pub, "holds": holds["b_public"]}, "cap_kept": all(holds.values())}
    if a.test_spectra:
        rec["test_file"] = test_file_sums(Path(a.test_spectra))
    path = RESULTS / f"{NAME}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if "external" in old:
        rec["external"] = old["external"]
    rec["note"] = a.note or old.get("note")
    path.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    (RESULTS / f"{NAME}.md").write_text(markdown(rec))
    log(f"wrote {path}: {holds}")


def cmd_external(a) -> None:
    path = RESULTS / f"{NAME}.json"
    if not path.exists() or "verdict" not in json.loads(path.read_text()):
        raise SystemExit("run `report` first")
    rec = json.loads(path.read_text())
    if "external" in rec:
        raise SystemExit(f"{path} already holds the external read: it is read once")
    if not rec["verdict"]["cap_kept"]:
        raise SystemExit("the criterion failed: the cap is not read on the external check")
    rec["external"] = {"datasets": {}, "runs_read": {}, "date": datetime.date.today().isoformat(), "git_commit": git_commit()}
    for ds in EXTERNAL:
        run_one("ranker_glacier_capped", ds, a)
        runs = {"ranker-glacier": Path(a.tree) / ds / VIEW / f"isomer_rank_{SHIPPED['ranker-glacier']}",
                "ranker_glacier_capped": Path(a.out) / ds / "isomer_rank_ranker_glacier_capped"}
        x = read(ds, a, runs, development=False)
        ts = touched_strata(x, development=False)
        rec["external"]["runs_read"][ds] = x["read"]
        rec["external"]["datasets"][ds] = {"molecules": {s: int(m.sum()) for s, m in {**x["sel"], **ts}.items()},
                                           "touched": int(x["sums"].touched.fillna(False).sum()),
                                           "ranker-glacier": EC.compare(x["rr"], {**x["sel"], **ts}, "ranker-glacier", "ranker_glacier_capped"),
                                           "first_guess": EC.first_guess_changes(x["firsts"], "ranker-glacier", "ranker_glacier_capped", x["pop"].index)}
    key = rec["external"]["datasets"]["casmi2022_transfer"]["ranker-glacier"]["key_row"]
    rec["external"]["key_row"] = key
    rec["external"]["key_row_lower_end_above_bar"] = bool(key["interval"][0] > BAR)
    rec["external"]["consequence"] = (None if key["interval"][0] > BAR else
                                      "the cap is not used in a set proposed for submission until the user decides (the key row's lower end is below -0.02)")
    path.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    (RESULTS / f"{NAME}.md").write_text(markdown(rec))
    log(f"wrote the external read into {path}")


# ---------------------------------------------------------------------------------------------------------- page

def markdown(rec: dict) -> str:
    fmt = EC.fmt
    v = rec["verdict"]
    a_, e_, p_ = v["a_natural_products_together"], v["b_enveda_natural_products"], v["b_public_natural_products"]
    ext = rec.get("external")
    kept = v["cap_kept"]
    failed = [w for w, x in (("(a)", a_), ("(b) on Enveda natural products", e_), ("(b) on Public natural products", p_)) if not x["holds"]]
    L = ["# The cap on the ranker's pooled cosine", "",
         f"{rec['date']}. Written by [`scripts/pooling_cap.py`](scripts/pooling_cap.py) from [`pooling_cap.json`](pooling_cap.json). The pooling: "
         "`pipeline/isomer_rank/scorers.py` (`POOLINGS`).", ""]
    verdict = ("**Both parts of the criterion hold: the cap is used in every set of weights built or fitted from now on.**" if kept else
               f"**The criterion fails ({'; '.join(failed)}): the pooling stays as scored.**")
    L += [f"**Result.** {verdict} `ranker-glacier` with the cap against `ranker-glacier` as shipped, every weight held, on the molecules the ranker "
          f"never saw: the three natural-product datasets together {fmt(a_)} (n {a_['n']}); Enveda natural products {fmt(e_)} (n {e_['n']}); Public natural "
          f"products {fmt(p_)} (n {p_['n']})."
          + ("" if not ext else f" The one external read (CASMI 2022 transfer's key row): {fmt(ext['key_row'])} (n {ext['key_row']['n']})."), ""]
    L += ["**What the cap is.** The ranker's cosine of a molecule is the mean of its spectra's cosines weighted by adduct ([M+H]+ and [M−H]− 1, "
          "[M+NH4]+ 0.4, formate and [M−2H2O+H]+ 0.3, [M+Na]+, [M+K]+, [M+Cl]−, [M−H2O+H]+ and [M−H2O−H]− 0.2), divided by the weights' sum. A molecule "
          "with only weak-adduct spectra is so restored to full strength. The cap divides by the larger of the sum and 1: a molecule with an [M+H]+ or "
          "[M−H]− spectrum is unchanged, one with a single [M+Na]+ spectrum keeps a fifth. No weight changes; the shortlist reads the same capped "
          "cosine.", ""]
    L += ["## The criterion (fixed on 14 November 2026, before any run)", "", rec["criterion"], "",
          "| part | molecules the ranker never saw | `ranker-glacier` as shipped → with the cap (difference [95 % interval]) | holds |", "|---|---:|---|---|",
          f"| (a) the three natural-product datasets together: the difference above zero | {a_['n']} | {fmt(a_)} | {'yes' if a_['holds'] else '**no**'} |",
          f"| (b) Enveda natural products: the lower end above −0.02 | {e_['n']} | {fmt(e_)} | {'yes' if e_['holds'] else '**no**'} |",
          f"| (b) Public natural products: the lower end above −0.02 | {p_['n']} | {fmt(p_)} | {'yes' if p_['holds'] else '**no**'} |", "",
          "The molecules: folds 0 to 4 (where the development choices are made), the ranker never saw them (`trained_on` false).", ""]
    L += ["## The molecules the cap touches", "",
          "Those whose spectra read by the ranker (with peaks, a known adduct and a usable precursor) weigh less than 1 together. \"At full strength "
          "without a weight-1 spectrum\": weak spectra whose weights sum to 1 or more (five [M+Na]+ spectra, say), which the cap leaves as they are.", "",
          "| dataset | molecules | touched | only [M+Na]+ or [M+K]+ | only other weak adducts | at full strength without a weight-1 spectrum |", "|---|---|---:|---:|---:|---:|"]
    for ds, x in rec["development"].items():
        for label, c in x["touched"].items():
            L.append(f"| {NAMES[ds]} | {label}: {c['molecules']:,} | {c['touched']} | {c['only [M+Na]+ or [M+K]+']} | {c['only other weak adducts']} | "
                     f"{c['full_strength_without_weight_1']} |")
    if rec.get("test_file"):
        t = rec["test_file"]
        L.append(f"| the public test file | every molecule: {t['molecules']:,} | {t['touched']} | {t['by_kind']['only [M+Na]+ or [M+K]+']} | "
                 f"{t['by_kind']['only other weak adducts']} | {t['full_strength_without_weight_1']} |")
    L.append("")
    strata = {**EC.STRATA, **TOUCHED_STRATA}
    L += ["## Beside the criterion", "", "Board-like MRR@25, each set as shipped → the same set with the cap, paired by molecule [95 % interval]. "
          "GNPS timsTOF stress is a stress set. A molecule the cap does not touch is scored exactly as before, so every difference comes from the "
          "touched ones.", ""]
    for name in ("ranker-glacier", "ranker", "ranker-fragments-analogues"):
        L += [f"**`{name}`**", "", "| dataset | " + " | ".join(strata.values()) + " |", "|---|" + "---|" * len(strata)]
        for ds, x in rec["development"].items():
            L.append(f"| {NAMES[ds]} | " + " | ".join(f"{fmt(x[name][s])} (n {x[name][s].get('n', 0)})" if s in x[name] else "–" for s in strata) + " |")
        L.append("")
    L += ["**The first guesses that change** (every molecule of the primary denominator, all folds)", "",
          "| dataset | set | molecules | first guess changed | between two formulas | within one formula |", "|---|---|---:|---:|---:|---:|"]
    for ds, x in rec["development"].items():
        for name, g in x["first_guess"].items():
            L.append(f"| {NAMES[ds]} | `{name}` | {g['molecules']:,} | {g['first_guess_changed']} | {g['of_them_between_two_formulas']} | {g['of_them_within_one_formula']} |")
    L += ["", "## The external check (read once, only if the criterion holds)", ""]
    if not ext:
        L += ["Not read." if not kept else "Not read yet.", ""]
    else:
        ext_strata = {**EC.EXTERNAL_STRATA, "touched": "the cap touches", "touched_never_seen": "touched, the ranker never saw"}
        L += [f"{ext['date']}. `ranker-glacier` with the cap against `ranker-glacier` as shipped.", "",
              "| dataset | " + " | ".join(ext_strata.values()) + " |", "|---|" + "---|" * len(ext_strata)]
        for ds, x in ext["datasets"].items():
            c = x["ranker-glacier"]
            L.append(f"| {NAMES[ds]} | " + " | ".join(f"{fmt(c[s])} (n {c[s].get('n', 0)})" if s in c else "–" for s in ext_strata) + " |")
        L += ["", ("The key row's lower end is above −0.02: nothing in this read keeps the cap from a set proposed for submission." if ext["key_row_lower_end_above_bar"]
                   else f"The key row's lower end is **below** −0.02: {ext['consequence']}."), ""]
    L += ["## The runs read", "", f"The runs with the cap are under `{rec['out']}`; the shipped sets' runs are the refactor check's in `{rec['tree']}` "
          "(`isomer_rank_<run>` of each dataset's `up_to_3_spectra`). Every run: the library on, the query's own twins hidden, the cosines from the caches.", ""]
    for r, s in RUNS.items():
        L.append(f"- `isomer_rank_{r}`: `{s}` with the cap, against `isomer_rank_{SHIPPED[s]}`")
    if rec.get("note"):
        L += ["", rec["note"]]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("run", "report", "external"))
    ap.add_argument("--tree", default=str(ROOT / "build" / "compare" / "new"))
    ap.add_argument("--spectra-runs", default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--cosines", default=None, help="the cosine caches, <dir>/<dataset>")
    ap.add_argument("--structures", default=None)
    ap.add_argument("--simulations", nargs="*", default=None)
    ap.add_argument("--simulation-cache", default=None)
    ap.add_argument("--glacier", default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--evaluation", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(DEVELOPMENT), choices=DEVELOPMENT)
    ap.add_argument("--configs", nargs="+", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--numba-cache", default=None)
    ap.add_argument("--code", default=str(ROOT))
    ap.add_argument("--test-spectra", default=None, help="report: the spectra step's output of the public test file")
    ap.add_argument("--note", default=None)
    a = ap.parse_args()
    if a.action == "run":
        for ds in a.datasets:
            for r in a.configs:
                run_one(r, ds, a)
    elif a.action == "report":
        cmd_report(a)
    else:
        cmd_external(a)


if __name__ == "__main__":
    main()
