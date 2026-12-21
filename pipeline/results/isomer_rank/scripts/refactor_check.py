"""The check of change A of pipeline/docs/ranking-stage-decoupled.md (the ranking stage in four steps under named sets
of weights, no change in behaviour): the ranking stage of the code before it (commit 3303fc0, which named the sets by
tier) and after it, run on the same inputs, every output compared within a tolerance.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/refactor_check.py run --code ROOT --tree TREE [--old-code] \
      --spectra-runs RUNS --reference R --ranker CKPT --glacier CKPT --cosines DIR --structures FILE \
      --simulations DIR ... --simulation-cache DIR [--matrix small|full] [--datasets ...] [--configs ...] [--processes 12]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/refactor_check.py compare --old TREE --new TREE --evaluation E \
      [--matrix small|full] [--name refactor_check] [--same-names] [--configs ...] [--datasets ...] [--no-answers DATASET ...]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/refactor_check.py page --summary DIR

The matrix (--matrix): `small`, the default, is three runs per dataset: the sets formula-only, ranker-glacier (the
default) and ranker-fragments-analogues, each with the board-like library condition only (the query's twins hidden).
`full` (an explicit option) is every set of weights under every library condition (15 runs per dataset), with the
cosines read from the caches and, on the four small datasets, computed again; it also compares the readings
pipeline_readings.py wrote into both trees. The record names the matrix that produced it.

run      the ranking stage of the checkout ROOT (in a fresh interpreter, so that a checkout of another commit can run;
         --old-code: its stage takes `tier` and `simulated`, not a set's name) in the matrix's configurations, over
         TREE/<dataset>/up_to_3_spectra/formula_to_isomer (a tree pipeline_readings.py wrote, with its hide files) and
         the spectra its chain read (RUNS/<dataset>/<view>/spectra), into TREE/<dataset>/up_to_3_spectra/
         isomer_rank_<configuration> (the old code's names with --old-code). A configuration whose record is there is
         not run again. The cosines are read from DIR/<dataset> unless the configuration ends in `_nocache` (the four
         small datasets only), which computes them with the checkpoint.
compare  every run of the matrix (or of --configs) on --datasets in the old tree beside the new tree's run of the same set and
         library condition (NEW_NAME; with --same-names the old tree is of today's names too, a tree of the code after
         change A, and each run is set beside its namesake): the
         candidates both kept, joined by molecule and key; per run the molecules, the rows, the molecules whose order
         differs, the swaps (two candidates in the other order) between candidates whose old scores differ by
         1e-4 or more (must be 0) and the candidates kept by one run only, the largest difference of each score column
         (at most 1e-4), the molecules whose answer moves, and the board-like MRR@25 (the twins hidden; within 0.001)
         of each set; on Enveda natural products, CASMI 2017 and TIMS Bench plant standards each molecule whose answer
         moves. --no-answers names datasets whose answers are not read: their runs are compared by the scores and the
         orders alone (the external check, when it may not be read). Writes pipeline/results/isomer_rank/<name>.json
         and .md.
page     pipeline_summary.py's outputs from a new tree (DIR/summary.json, per_molecule.csv and pipeline_readings.md)
         against the committed standard page of 3303fc0's names (pipeline/results/evaluation/pipeline_readings/ at that
         commit, read with `git show`): every number of summary.json under its new name (OLD_SUMMARY_KEYS) within 0.001,
         per_molecule.csv's places per reading, and the page's lines. Prints what differs; writes nothing.
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import RESULTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
VIEW = "up_to_3_spectra"
VIEWS = ("up_to_3_spectra", "up_to_1_spectrum", "up_to_8_spectra")
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "casmi2017", "casmi2022_transfer", "public_natural_products", "gnps_timstof_stress")
SMALL = ("enveda_natural_products", "timsbench_plant_standards", "casmi2017", "casmi2022_transfer")
LISTED = ("enveda_natural_products", "casmi2017", "timsbench_plant_standards")  # each molecule whose answer moves is listed
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}
COMMIT_BEFORE = "3303fc0"
SCORE_TOL, ORDER_TOL, READING_TOL = 1e-4, 1e-4, 1e-3
# the old code's tier (and GLACIER's term) for each set of weights; the sets' names are pipeline/isomer_rank/weights.py's
OLD_TIER = {"formula-only": (0, None), "ranker": (1, False), "ranker-glacier": (1, None), "ranker-fragments": (2, None), "ranker-fragments-analogues": (3, None)}
OLD_LABEL = {"formula-only": "t0", "ranker": "t1plain", "ranker-glacier": "t1", "ranker-fragments": "t2", "ranker-fragments-analogues": "t3"}
# the runs beside the readings': new name -> (set of weights, library condition, cosine cache)
CONFIGS = {f"{s.replace('-', '_')}_{c}{run}": (s, c, True)
           for s, c, run in [("ranker", "nolib", ""), ("ranker", "twins", ""), ("ranker", "noref", ""),
                             ("ranker-glacier", "twins", "_run"), ("ranker-glacier", "noref", "_run"),
                             ("ranker-fragments", "nolib", ""), ("ranker-fragments", "twins", ""), ("ranker-fragments", "noref", ""),
                             ("ranker-fragments-analogues", "twins", "_run"), ("ranker-fragments-analogues", "noref", "_run")]}
CONFIGS.update({f"{s.replace('-', '_')}_nolib_nocache": (s, "nolib", False) for s in ("ranker", "ranker-glacier", "ranker-fragments", "ranker-fragments-analogues")})
READINGS = {f"{s.replace('-', '_')}_{c}": (s, c, True) for s, c in [("formula-only", "nolib"), ("formula-only", "twins"), ("formula-only", "noref"),
                                                                     ("ranker-glacier", "nolib"), ("ranker-fragments-analogues", "nolib")]}  # pipeline_readings.py's


def old_name(new: str) -> str:
    """The old tree's directory name of a new configuration: the old code named its runs by tier (t1plain: tier 1
    without GLACIER's term)."""
    s, c, cached = {**CONFIGS, **READINGS}[new]
    run = "_run" if new.endswith("_run") else ""
    return f"{OLD_LABEL[s]}_{c}{run}" + ("" if cached else "_nocache")


NEW_NAME = {old_name(n): n for n in {**CONFIGS, **READINGS}}
MATRIX_TEXT = {"small": "Three runs per dataset, the script's default: the sets `formula-only`, `ranker-glacier` and `ranker-fragments-analogues`, each with "
                        "the board-like library condition only (the query's twins hidden).",
               "full": "Every set of weights under every library condition (`--matrix full`): the five sets with the library off, with the twins hidden "
                       "and with no reference spectrum (the readings' runs of pipeline_readings.py and the script's own), with the cosines read from the caches "
                       "and, on the four small datasets, computed again; and the readings of the one- and eight-spectrum views."}
MATRICES = {"small": ("formula_only_twins", "ranker_glacier_twins_run", "ranker_fragments_analogues_twins_run"),  # the default: 3 runs a dataset
            "full": tuple(CONFIGS) + tuple(READINGS)}  # every set under every library condition (READINGS: pipeline_readings.py's own runs)
FLOATS = ("score", "prior", "formula", "spectral", "fragment", "analogue", "simulated", "library_cosine")
RUNNER = """
import json, sys
sys.path.insert(0, sys.argv[1])
from pipeline.isomer_rank import stage
kw = json.loads(sys.argv[2])
stage.run(**kw)
"""


def run_config(name: str, ds: str, a) -> None:
    s, cond, cached = {**CONFIGS, **READINGS}[name]
    d = Path(a.tree) / ds / VIEW
    out = d / f"isomer_rank_{old_name(name) if a.old_code else name}"
    if (out / "record.json").exists():
        print(f"{out}: there", flush=True)
        return
    if not cached and ds not in SMALL:
        return
    kw = {"candidates": str(d / "formula_to_isomer"), "spectra": str(Path(a.spectra_runs) / ds / VIEW / "spectra"), "out": str(out),
          "reference": None if cond == "nolib" else a.reference, "hide": None if cond == "nolib" else str(d / f"hide_{cond}.parquet"),
          "ranker": a.ranker, "cosines": str(Path(a.cosines) / ds) if cached and s != "formula-only" else None, "threads": a.processes,
          "processes": a.processes, "simulations": a.simulations, "simulation_cache": a.simulation_cache, "glacier": a.glacier}
    if a.old_code:
        kw.update({"tier": OLD_TIER[s][0], "simulated": OLD_TIER[s][1]})
    else:
        kw["weights"] = s
    if s == "ranker-fragments-analogues":
        kw.update({"analogue_reference": a.reference, "analogue_hide": str(d / "hide_noref.parquet"), "structures": a.structures})
    t = time.time()
    env = {**os.environ, "NUMBA_CACHE_DIR": str(Path(a.numba_cache).resolve())} if a.numba_cache else None
    r = subprocess.run([sys.executable, "-I", "-B", "-c", RUNNER, str(Path(a.code).resolve()), json.dumps(kw)], env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{out}: the stage of {a.code} failed\n{r.stderr[-4000:]}")
    print(f"{out}: {time.time() - t:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------------- the compare

def answers(ds: str, evaluation) -> tuple[dict, pd.Series]:
    """The accepted answers' keys per case of the primary denominator, and whether each case is reachable."""
    from pipeline.evaluation import catalog
    kw = {} if evaluation is None else {"root": evaluation}
    pop = catalog.population(ds, **kw)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    acc = catalog.answers(ds, **kw).groupby("case_id").metric_key.agg(set).to_dict()
    return {m: acc.get(m, set()) for m in pop.index}, pop.structure_availability.eq("independently_available")


def places(t: pd.DataFrame, accepted: dict) -> pd.Series:
    """The place of each case's first accepted answer among the kept candidates (NaN: none of them)."""
    hit = t[[k in accepted.get(m, ()) for m, k in zip(t.molecule_id, t.key)]]
    p = hit.groupby("molecule_id")["rank"].min()
    return p.reindex(list(accepted)).astype(float)


def board_like(p: pd.Series, reachable: pd.Series) -> float:
    r = reachable.reindex(p.index).fillna(False).to_numpy(bool)
    v = np.where(r & (p.to_numpy() <= 25), 1.0 / p.to_numpy(), 0.0)
    return float(np.nan_to_num(v).mean())


def compare_run(old: Path, new: Path, accepted: dict | None, reachable: pd.Series | None, twins: bool) -> dict:
    cols = ["molecule_id", "rank", "key", "promoted", *FLOATS]
    a, b = pq.read_table(old / "ranked.parquet", columns=cols).to_pandas(), pq.read_table(new / "ranked.parquet", columns=cols).to_pandas()
    j = a.merge(b, on=["molecule_id", "key"], suffixes=("_old", "_new"), how="outer", indicator=True)
    both = j[j["_merge"] == "both"]
    out = {"molecules": int(a.molecule_id.nunique()), "rows": [len(a), len(b)], "kept_by_one_run_only": int((j["_merge"] != "both").sum())}
    diffs = {}
    for c in FLOATS:
        x, y = both[f"{c}_old"].to_numpy(np.float64), both[f"{c}_new"].to_numpy(np.float64)
        same_null = np.isnan(x) == np.isnan(y)
        fin = ~np.isnan(x) & ~np.isnan(y)
        diffs[c] = {"largest_difference": float(np.abs(x[fin] - y[fin]).max()) if fin.any() else 0.0, "null_where_null": bool(same_null.all())}
    out["floats"] = diffs
    out["largest_score_difference"] = max(v["largest_difference"] for v in diffs.values())
    # the order: the molecules whose kept keys are not in the same order, and the swaps between candidates whose old order keys differ
    ka = a.groupby("molecule_id", sort=True).key.apply(list)
    kb = b.groupby("molecule_id", sort=True).key.apply(list)
    moved = [m for m in ka.index if ka[m] != kb.get(m)]
    out["molecules_order_differs"] = len(moved)
    bad, swaps = 0, 0
    sub = both[both.molecule_id.isin(set(moved))]
    for m, g in sub.groupby("molecule_id", sort=False):
        ro, rn, so = g.rank_old.to_numpy(), g.rank_new.to_numpy(), g.score_old.to_numpy()
        po, lo = g.promoted_old.to_numpy(bool), np.nan_to_num(g.library_cosine_old.to_numpy(np.float64), nan=-1.0)
        inv = (ro[:, None] < ro[None, :]) & (rn[:, None] > rn[None, :])
        swaps += int(inv.sum())
        key_o = np.where(po, lo, so)  # the old order's key: the library cosine for a library hit, the score otherwise
        tied = (po[:, None] == po[None, :]) & (np.abs(key_o[:, None] - key_o[None, :]) < ORDER_TOL)
        bad += int((inv & ~tied).sum())
    out["swaps"], out["swaps_outside_the_tolerance"] = swaps, bad
    if accepted is None:  # the answers are not read (--no-answers): the scores and the orders alone
        out["answers_read"] = False
        out["answers_moved_list"] = []
    else:
        pa_, pb = places(a, accepted), places(b, accepted)
        moved_answer = pa_.index[~((pa_ == pb) | (pa_.isna() & pb.isna()))]
        out["answers_moved"] = int(len(moved_answer))
        out["answers_moved_list"] = [{"molecule_id": m, "old": None if np.isnan(pa_[m]) else int(pa_[m]), "new": None if np.isnan(pb[m]) else int(pb[m])}
                                     for m in moved_answer]
        if twins:
            out["board_like_mrr25"] = [round(board_like(pa_, reachable), 4), round(board_like(pb, reachable), 4)]
    out["within_tolerance"] = bool(out["largest_score_difference"] <= SCORE_TOL and bad == 0
                                   and all(v["null_where_null"] for v in diffs.values())
                                   and ("board_like_mrr25" not in out or abs(out["board_like_mrr25"][1] - out["board_like_mrr25"][0]) <= READING_TOL))
    out["molecules_parquet_equal"] = bool(pq.read_table(old / "molecules.parquet").equals(pq.read_table(new / "molecules.parquet")))
    out["cause"] = cause(out)
    return out


def cause(r: dict) -> str:
    if r["largest_score_difference"] == 0 and r["molecules_order_differs"] == 0 and not r["kept_by_one_run_only"]:
        return "identical"
    parts = []
    if r["largest_score_difference"] > 0:
        parts.append(f"scores differ by up to {r['largest_score_difference']:.1e}: the order of the floating-point additions (the combiner sums the weighted "
                     "scorers in one loop)")
    else:
        parts.append("scores identical")
    if r["molecules_order_differs"]:
        parts.append(f"{r['molecules_order_differs']} molecules reorder, {r['swaps']} swaps, "
                     + ("all between candidates whose old scores tie within 1e-4 (the one tie rule, or a last-bit difference)" if not r["swaps_outside_the_tolerance"]
                        else f"{r['swaps_outside_the_tolerance']} of them between candidates whose old scores differ: not a tie"))
    if r["kept_by_one_run_only"]:
        parts.append(f"{r['kept_by_one_run_only']} candidates kept by one run only, at the 100th place")
    return "; ".join(parts)


def compare(a) -> dict:
    rows = []
    configs = list(a.configs or MATRICES[a.matrix])
    unread = set(getattr(a, "no_answers", None) or ())
    for ds in a.datasets:
        accepted, reachable = (None, None) if ds in unread else answers(ds, a.evaluation)
        for view in VIEWS:
            o, n = Path(a.old) / ds / view, Path(a.new) / ds / view
            if not o.is_dir() or (getattr(a, "same_names", False) and not n.is_dir()):  # with --same-names, the views the new tree ran
                continue
            for run in sorted(p.name for p in o.glob("isomer_rank_*") if (p / "record.json").exists()):
                old = run[len("isomer_rank_"):]
                new = (old if old in {**CONFIGS, **READINGS} else None) if getattr(a, "same_names", False) else NEW_NAME.get(old)
                if new is None or new not in configs:
                    continue
                s, cond, cached = {**CONFIGS, **READINGS}[new]
                row = {"dataset": ds, "view": view, "set": s, "library": cond,
                       "cosines": "none" if s == "formula-only" else ("cache" if cached and view == VIEW else "computed"), "old": old, "new": new}
                if not (n / f"isomer_rank_{new}" / "record.json").exists():
                    rows.append({**row, "missing_in_new": True})
                    continue
                c = compare_run(o / run, n / f"isomer_rank_{new}", accepted, reachable, cond == "twins")
                if ds not in LISTED:
                    c["answers_moved_list"] = []
                rows.append({**row, **c})
                print(ds, view, new, c["within_tolerance"], c["largest_score_difference"], c["molecules_order_differs"], c.get("answers_moved"), c.get("board_like_mrr25"), flush=True)
    same = bool(getattr(a, "same_names", False))
    return {"what": ("two trees of the ranking stage after change A of pipeline/docs/ranking-stage-decoupled.md (today's names in both), on the same inputs, every "
                     "output compared within the tolerance (pipeline/results/isomer_rank/scripts/refactor_check.py --same-names)" if same else
                     "change A of pipeline/docs/ranking-stage-decoupled.md: the ranking stage before it (3303fc0, sets named by tier) and after it, on the same inputs, "
                     "every output compared within the tolerance (pipeline/results/isomer_rank/scripts/refactor_check.py)"),
            "same_names": same, "answers_not_read": sorted(unread), "configurations_compared": configs, "datasets": list(a.datasets),
            "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "old": str(a.old), "new": str(a.new),
            "old_code": json.loads((Path(a.old) / "code.json").read_text()) if (Path(a.old) / "code.json").exists() else None,
            "new_code": json.loads((Path(a.new) / "code.json").read_text()) if (Path(a.new) / "code.json").exists() else None,
            "tolerance": {"score": SCORE_TOL, "swap_between_old_scores_closer_than": ORDER_TOL, "board_like_mrr25": READING_TOL},
            "matrix": {"name": a.matrix, "configurations": list(MATRICES[a.matrix])},
            "old_names": {k: (k if same else old_name(k)) for k in configs}, "runs": rows,
            "all_within_tolerance": all(r.get("within_tolerance") for r in rows), "runs_compared": len(rows)}


def markdown(rec: dict, name: str) -> str:
    rows = [r for r in rec["runs"] if not r.get("missing_in_new")]
    n_ok = sum(bool(r.get("within_tolerance")) for r in rows)
    n_same = sum(r.get("cause") == "identical" for r in rows)
    same = rec.get("same_names")
    what = ("**What is compared.** Two trees of the ranking stage after change A, both with today's names: the before tree's runs "
            f"(`{rec['old']}`, code {(rec.get('old_code') or {}).get('git_commit')}) and the after tree's (`{rec['new']}`, code "
            f"{(rec.get('new_code') or {}).get('git_commit')}), run on the same candidates, spectra, hide files, reference spectra, cosine caches and GLACIER "
            "simulations." if same else
            "**What is compared.** The ranking stage of commit `3303fc0` (sets of weights named by tier) and the stage after change A (the shortlist, the scorers, "
            "the prior and one combiner under named sets of weights: [the design](../../docs/ranking-stage-decoupled.md), section 6), run on the same candidates, "
            "spectra, hide files, reference spectra, cosine caches and GLACIER simulations.")
    matrix = (f"**The runs:** {', '.join(f'`{c}`' for c in rec['configurations_compared'])} on {', '.join(NAMES[d] for d in rec['datasets'])}."
              if same else f"**The matrix: {rec['matrix']['name']}.** " + (MATRIX_TEXT[rec["matrix"]["name"]]))
    unread = rec.get("answers_not_read") or []
    L = ["# The ranking stage: the check that nothing moved" if same else "# The ranking stage in four steps: the check that nothing moved", "",
         f"{rec['date']}. Written by [`scripts/refactor_check.py`](scripts/refactor_check.py) from [`{name}.json`]({name}.json).", "",
         what + " The tolerance, the user's of 14 November 2026: every score within "
         f"{SCORE_TOL:g}; two candidates swap places only when their old scores differ by less than {ORDER_TOL:g}; the board-like MRR@25 (the twins hidden) of "
         f"each dataset and set within {READING_TOL:g}" + (f", read only where the answers are read: not on {', '.join(NAMES[d] for d in unread)}, whose runs are "
                                                           "compared by the scores and the orders alone" if unread else "") + ".", "",
         matrix, "",
         f"**Result: {n_ok} of {len(rows)} runs within the tolerance; {n_same} identical.**" + ("" if rec["all_within_tolerance"] else " The others are marked below."), "",
         "| dataset | view | set of weights | library | cosines | molecules | molecules reordered | swaps outside the tolerance | answers moved | largest score difference | board-like MRR@25, before → after | within | cause |",
         "|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|"]
    for r in rec["runs"]:
        if r.get("missing_in_new"):
            L.append(f"| {NAMES[r['dataset']]} | {r['view']} | `{r['set']}` | {r['library']} | {r['cosines']} | | | | | | | not run with the new code | |")
            continue
        bl = r.get("board_like_mrr25")
        L.append(f"| {NAMES[r['dataset']]} | {r['view']} | `{r['set']}` | {r['library']} | {r['cosines']} | {r['molecules']:,} | {r['molecules_order_differs']} | "
                 f"{r['swaps_outside_the_tolerance']} | {r.get('answers_moved', 'not read')} | {r['largest_score_difference']:.1e} | "
                 f"{'-' if not bl else f'{bl[0]:.4f} → {bl[1]:.4f}'} | {'yes' if r['within_tolerance'] else '**no**'} | {r['cause']} |")
    listed = [(r, m) for r in rows for m in r.get("answers_moved_list", [])]
    shown = [d for d in LISTED if d in rec.get("datasets", LISTED) and d not in unread]
    L += ["", f"**The molecules whose answer moved** on {', '.join(NAMES[d] for d in shown)} (every run): " + ("none." if not listed else "")]
    for r, m in listed:
        L.append(f"- {NAMES[r['dataset']]}, {r['view']}, `{r['set']}`, {r['library']}: {m['molecule_id']}, place {m['old']} → {m['new']}")
    L += ["", "The score columns compared: " + ", ".join(f"`{c}`" for c in FLOATS) + ", over the candidates both runs kept (joined by molecule and key). "
          "\"Computed\" cosines (every run of the one- and eight-spectrum views, and the runs so marked) come from the checkpoint; the other runs read them "
          "from the cosine caches of the three-spectrum view.", "",
          *([] if same else ["## How it was run", "",
          "Both trees hold the same candidates (the isomer stage run once by the old code, `pipeline_readings.py --reuse` of this box's `build/evaluation_runs`, and "
          "copied) and the same hide files; both read the same reference spectra, cosine caches, structure table, GLACIER stores and one shared GLACIER cache (the "
          "old runs simulated what no store held, the new runs read it), with the same process and thread counts. The old tree's runs carry the old code's "
          "names (`t0`, `t1`, `t1plain` for the ranker without GLACIER's term, `t2`, `t3`); the record maps them.", "", "```sh",
          "# the candidates: the old code's readings tree (a checkout at 3303fc0; --reuse runs only the isomer stage and the ranking), its",
          "# formula_to_isomer and hide files copied into TREE_NEW; with --matrix full the new code's readings over the same tree as well",
          "(cd OLD && python -I -B pipeline/results/evaluation/scripts/pipeline_readings.py --out TREE_OLD --reuse RUNS --cosines CACHES ... --processes 16)",
          *(["python -I pipeline/results/evaluation/scripts/pipeline_readings.py --out TREE_NEW --reuse RUNS --cosines CACHES ... --processes 16"]
            if rec["matrix"]["name"] == "full" else []),
          f"python -I pipeline/results/isomer_rank/scripts/refactor_check.py run --matrix {rec['matrix']['name']} --code OLD --old-code --tree TREE_OLD ... --processes 12",
          f"python -I pipeline/results/isomer_rank/scripts/refactor_check.py run --matrix {rec['matrix']['name']} --code . --tree TREE_NEW ... --processes 12",
          f"python -I pipeline/results/isomer_rank/scripts/refactor_check.py compare --matrix {rec['matrix']['name']} --old TREE_OLD --new TREE_NEW --evaluation E", "```"])]
    if rec.get("note"):
        L += ["", rec["note"]]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------- the page

def leaves(d, prefix="") -> dict:
    """Every leaf of a JSON record by its path."""
    if isinstance(d, dict):
        return {k: v for key, x in d.items() for k, v in leaves(x, f"{prefix}{key}.").items()}
    if isinstance(d, list):
        return {k: v for i, x in enumerate(d) for k, v in leaves(x, f"{prefix}{i}.").items()}
    return {prefix[:-1]: d}


F, G, A, R = "formula_only", "ranker_glacier", "ranker_fragments_analogues", "ranker"
OLD_SUMMARY_KEYS = {"tier0": F, "tier1": G, "tier3": A, "tier1_minus_tier0": f"{G}_minus_{F}", "hit@25_tier3": f"hit@25_{A}", "tier3_minus_tier1": f"{A}_minus_{G}",
                    "mrr_given_hit_tier3": f"mrr_given_hit_{A}", "tier0_library_off": f"{F}_library_off", "tier1_library_off": f"{G}_library_off",
                    "tier3_library_off": f"{A}_library_off", "tier0_nolib": f"{F}_nolib", "tier1_nolib": f"{G}_nolib", "tier0_twins": f"{F}_twins",
                    "tier1_twins": f"{G}_twins", "answer_first_under_t0_twins": f"answer_first_under_{F}_twins",
                    **{f"t{t}_{c}": f"{x}_{c}" for t, x in ((0, F), (1, G), (3, A)) for c in ("nolib", "twins", "noref")}}


def new_key(path: str) -> str:
    """A leaf's path of 3303fc0's summary.json under today's names: the board's and the earlier pipelines' tier 1 was
    the ranker without GLACIER's term, today's default holds it."""
    parts = path.split(".")
    if parts[0] in ("board", "board_previous"):
        return ".".join({"tier0": F, "tier1": R, "tier3": A}.get(p, p) for p in parts)
    if parts[0] == "board_current":
        return ".".join({"tier1": G, "tier3": A}.get(p, p) for p in parts)
    return ".".join(OLD_SUMMARY_KEYS.get(p, p) for p in parts)


def git_show(path: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{COMMIT_BEFORE}:{path}"], capture_output=True, text=True, check=True).stdout


def page(summary: Path) -> dict:
    """The new summary against 3303fc0's committed one (pipeline_summary.py's outputs)."""
    base = "pipeline/results/evaluation/pipeline_readings"
    a = {new_key(k): v for k, v in leaves(json.loads(git_show(f"{base}/summary.json"))).items()}
    b = leaves(json.loads((Path(summary) / "summary.json").read_text()))
    skip = ("date", "runs", "what", "pipeline.isomer_stage.git_commit", "pipeline.formula_stages_reused_from")
    keep = lambda k: not (k in skip or k.startswith("configurations."))  # noqa: E731 (configurations: their text, changed on purpose)
    moved, other, missing = [], [], []
    for k in sorted(set(a) | set(b)):
        if not keep(k):
            continue
        x, y = a.get(k, "<absent>"), b.get(k, "<absent>")
        if x == y:
            continue
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            (moved if abs(x - y) <= READING_TOL else other).append({"key": k, "before": x, "after": y})
        else:
            missing.append({"key": k, "before": x, "after": y})
    ca = pd.read_csv(io.StringIO(git_show(f"{base}/per_molecule.csv")), low_memory=False)
    ca = ca.rename(columns={c: f"place_{OLD_SUMMARY_KEYS[c[len('place_'):]]}" for c in ca.columns if c.startswith("place_t")})
    cb = pd.read_csv(Path(summary) / "per_molecule.csv", low_memory=False)
    same_rows = ca.shape == cb.shape and list(ca.columns) == list(cb.columns) and bool((ca[["case_id", "dataset", "view"]] == cb[["case_id", "dataset", "view"]]).all().all())
    places_differ = {c: int(((ca[c] != cb[c]) & ~(ca[c].isna() & cb[c].isna())).sum()) for c in ca.columns if c.startswith("place_")} if same_rows else None
    other_cols = [c for c in ca.columns if not c.startswith("place_")]
    others_equal = bool(same_rows and ca[other_cols].equals(cb[other_cols]))
    la = git_show("pipeline/results/evaluation/pipeline_readings.md").splitlines()
    lb = (Path(summary) / "pipeline_readings.md").read_text().splitlines()
    out = {"summary_leaves": len(a), "numbers_moved_within_0.001": moved, "numbers_moved_beyond_0.001": other, "keys_not_matched": missing,
           "per_molecule_csv": {"same_rows_and_columns": same_rows, "places_differing_by_column": places_differ, "other_columns_equal": others_equal},
           "page_lines": [len(la), len(lb)]}
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=("run", "compare", "page"))
    ap.add_argument("--code", default=str(ROOT), help="run: the checkout whose ranking stage runs")
    ap.add_argument("--old-code", action="store_true", help="run: the checkout's stage takes tier and simulated (the code before the change)")
    ap.add_argument("--tree", help="run: the output tree (pipeline_readings.py --out)")
    ap.add_argument("--spectra-runs", help="run: the tree holding each dataset's spectra step (pipeline_readings.py --reuse)")
    ap.add_argument("--reference", help="run: the reference spectra")
    ap.add_argument("--ranker", help="run: the ranker's checkpoint")
    ap.add_argument("--glacier", help="run: GLACIER's checkpoint")
    ap.add_argument("--cosines", help="run: the cosine caches, <dir>/<dataset>")
    ap.add_argument("--structures", help="run: the analogue term's fingerprints of the library molecules")
    ap.add_argument("--simulations", nargs="*", default=[], help="run: GLACIER's stores")
    ap.add_argument("--simulation-cache", default=None, help="run: GLACIER's cache (read first, appended to)")
    ap.add_argument("--numba-cache", default=None, help="run: NUMBA_CACHE_DIR of the runs (so that nothing is written into another checkout)")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--matrix", choices=tuple(MATRICES), default="small",
                    help="run, compare: small (default; formula-only, ranker-glacier and ranker-fragments-analogues, twins hidden) or full (every set under every library condition)")
    ap.add_argument("--configs", nargs="+", default=None, choices=list(CONFIGS) + list(READINGS), help="run, compare: these configurations in place of the matrix's")
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--old", help="compare: the tree of the code before the change")
    ap.add_argument("--new", help="compare: the tree of the code after it")
    ap.add_argument("--evaluation", default=None, help="compare: the evaluation build (the answers and strata)")
    ap.add_argument("--name", default="refactor_check", help="compare: the stem of the record and page written")
    ap.add_argument("--note", default=None, help="compare: a paragraph for the page's end (how long the runs took, say)")
    ap.add_argument("--summary", help="page: the directory pipeline_summary.py wrote summary.json, per_molecule.csv and the page into")
    ap.add_argument("--same-names", action="store_true", help="compare: the old tree is of today's names too (a tree of the code after change A)")
    ap.add_argument("--no-answers", nargs="+", default=[], choices=DATASETS,
                    help="compare: datasets whose answers are not read (their runs compared by the scores and the orders alone)")
    a = ap.parse_args()
    if a.action == "page":
        page(Path(a.summary))
        return
    if a.action == "run":
        Path(a.tree).mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["git", "-C", str(a.code), "rev-parse", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(a.code), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
        (Path(a.tree) / "code.json").write_text(json.dumps({"code": str(Path(a.code).resolve()), "git_commit": r.stdout.strip() + ("-dirty" if dirty else "")}) + "\n")
        for ds in a.datasets:
            for c in a.configs or MATRICES[a.matrix]:
                run_config(c, ds, a)
        return
    rec = compare(a)
    rec["note"] = a.note
    (RESULTS / f"{a.name}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    (RESULTS / f"{a.name}.md").write_text(markdown(rec, a.name))
    print(f"wrote {RESULTS / (a.name + '.md')}: {sum(bool(r.get('within_tolerance')) for r in rec['runs'])} of {rec['runs_compared']} runs within the tolerance")


if __name__ == "__main__":
    main()
