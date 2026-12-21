"""Every move of the public board between the nine pipelines it scored, set against the move of CASMI 2022 transfer's
readings: the record behind the board rule of AGENTS.md.

  .venv/bin/python -I pipeline/results/evaluation/scripts/board_moves.py             # board_moves.json and .md
  .venv/bin/python -I pipeline/results/evaluation/scripts/board_moves.py extract [--sim50 FILE]   # the copied places (once)

Reads committed per-molecule tables of CASMI 2022 transfer in the three-spectrum view: the current pipeline's
(pipeline_readings/per_molecule.csv: the sets ranker-glacier and ranker-fragments-analogues), the pipelines of 11, 12
and 13 November 2026 (pipeline_readings/submitted_2026-11-1*/per_molecule.csv, whose columns name the tiers of that day:
pipeline/isomer_rank/README.md, "The sets of weights"), and board_moves/places.csv: the places of the
two pipelines whose tables are not in the working tree, copied once by `extract` from the table at commit ffa0997
(notebook version 6) and from the sim50 reading of this box (build/simulated_finetune/readings_sim50/,
notebook version 7). Nothing new is read on the external check: these are readings already made, tabulated again.

The reading of a pipeline is board-like MRR@25 (the library rule with the query's own twins hidden, an unreachable
molecule 0) over strata of the current table: the row of AGENTS.md (the molecules the ranker never saw, reachable, with
no reference spectrum left and an annotated answer: 172), the PubChem-only answers of the same stratum (201), the whole
stratum (373) and every molecule (468). A molecule a table lacks counts 0. Writes pipeline/results/evaluation/
board_moves/board_moves.json and board_moves.md.
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.formula_to_isomer import ROOT  # noqa: E402
from pipeline.formula_to_isomer.index import git_commit  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
READINGS = HERE / "pipeline_readings"
OUT = HERE / "board_moves"
PLACES = OUT / "places.csv"
DATASET, VIEW = "casmi2022_transfer", "up_to_3_spectra"
V6_COMMIT = "ffa0997"  # the standard page of 12 November 2026, 04:01: the pipeline of notebook version 6
SIM50 = ROOT / "build" / "simulated_finetune" / "readings_sim50" / DATASET / VIEW / "per_molecule.parquet"
FACTOR = 0.57  # the factor of the rule written on 13 November 2026 (pipeline/results/isomer_rank/joint_evidence.md)
WITHIN = 0.01
NOISE = 0.03  # the archive's: board differences under it are noise (legacy-pipeline/POLICY.md)
# (name, notebook, public score, table, column): pipeline/deploy/README.md, "Submissions"
PIPELINES = [
    ("formula-only, fixed cut", "version 3", 0.188, "submitted_2026-11-11", "place_t0_twins"),
    ("the ranker (final30), fixed cut", "version 4", 0.264, "submitted_2026-11-11", "place_t1_twins"),
    ("the ranker (final30), cut by share", "version 6", 0.264, "places", "place_t1_twins_v6"),
    ("the ranker (sim50)", "version 7", 0.347, "places", "place_t1_twins_v7"),
    ("the ranker (sim67)", "version 8", 0.348, "submitted_2026-11-12", "place_t1_twins"),
    ("the ranker, λ 0.5 and b 70", "version 10", 0.328, "submitted_2026-11-13", "place_t1_twins"),
    ("fragments and analogues on those weights", "version 9", 0.371, "submitted_2026-11-13", "place_t3_twins"),
    ("ranker-fragments-analogues (flat)", "version 12", 0.386, "current", "place_ranker_fragments_analogues_twins"),
    ("ranker-glacier (the ranker with GLACIER's term)", "glacier version 1", 0.392, "current", "place_ranker_glacier_twins")]  # the dated tables keep their tier columns
# (from, to, the change, whether it brings GLACIER's simulations into the pipeline for the first time): the eight moves
# between pipelines that differ by one change. sim50 and sim67 were both trained with GLACIER's simulated spectra (half
# and two thirds of each epoch's molecules, pipeline/results/simulated_finetune/README.md): the move from final30 to sim50
# brings them in; sim50 -> sim67 and every move after it is between pipelines that already hold them.
MOVES = [("version 3", "version 4", "formula-only → the ranker", False),
         ("version 4", "version 6", "fixed cut → cut by share", False),
         ("version 6", "version 7", "ranker retrained with GLACIER's simulations (sim50)", True),
         ("version 7", "version 8", "sim50 → sim67 (more of GLACIER's simulations in the ranker's training)", False),
         ("version 8", "version 10", "λ 0.5 and b 70", False),
         ("version 10", "version 9", "fragment and analogue terms on those weights", False),
         ("version 8", "version 12", "fragment and analogue terms, flat", False),
         ("version 8", "glacier version 1", "GLACIER's term", True)]
# the moves FACTOR was fitted on (joint_evidence.md: versions 8 -> 10, 8 -> 9 and 8 -> 12; 10 -> 9 is the difference of two of them)
FITTED_ON = {("version 8", "version 10"), ("version 10", "version 9"), ("version 8", "version 12")}
STRATA = {"annotated": "the row: never seen, reachable, no reference spectrum left, annotated answer",
          "pubchem_only": "the same stratum, PubChem-only answer", "stratum": "never seen, reachable, no reference spectrum left", "all": "every molecule"}


def table(path) -> pd.DataFrame:
    m = pd.read_csv(path, low_memory=False)
    return m[(m["view"] == VIEW) & (m.dataset == DATASET)].set_index("case_id")


def extract(sim50=SIM50) -> None:
    """board_moves/places.csv: CASMI 2022 transfer's board-like places of notebook versions 6 and 7, copied from the
    table at commit ffa0997 and from the sim50 reading of this box."""
    v6 = table(StringIO(subprocess.run(["git", "-C", str(ROOT), "show", f"{V6_COMMIT}:pipeline/results/evaluation/pipeline_readings/per_molecule.csv"],
                                       capture_output=True, text=True, check=True).stdout))
    v7 = pd.read_parquet(sim50, columns=["place_t1_twins"])
    cur = table(READINGS / "per_molecule.csv")
    out = pd.DataFrame(index=cur.index)
    out["place_t1_twins_v6"] = v6.place_t1_twins.reindex(out.index)
    out["place_t1_twins_v7"] = v7.place_t1_twins.reindex(out.index)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(PLACES)
    print(f"wrote {PLACES}: {len(out)} molecules; version 6 holds {int(v6.index.isin(out.index).sum())}, version 7 {int(v7.index.isin(out.index).sum())}")


def board_like(places: pd.Series, reachable: pd.Series) -> pd.Series:
    p = pd.to_numeric(places, errors="coerce")
    return pd.Series(np.where(reachable.to_numpy() & (p >= 1).to_numpy() & (p <= 25).to_numpy(), 1.0 / p, 0.0), index=places.index)


def build() -> dict:
    cur = table(READINGS / "per_molecule.csv")
    tables = {"current": cur, "places": pd.read_csv(PLACES).set_index("case_id"),
              **{n: table(READINGS / n / "per_molecule.csv") for n in ("submitted_2026-11-11", "submitted_2026-11-12", "submitted_2026-11-13")}}
    seen, reach = cur.trained_on.astype(bool), cur.reachable.astype(bool)
    noref = cur.n_target_references_surviving.fillna(0) == 0
    po = cur.pubchem_only.fillna(False).astype(bool)
    stratum = ~seen & reach & noref
    groups = {"annotated": stratum & ~po, "pubchem_only": stratum & po, "stratum": stratum, "all": pd.Series(True, index=cur.index)}
    pipelines = []
    for name, nb, board, src, col in PIPELINES:
        t = tables[src]
        rr = board_like(t[col].reindex(cur.index), reach)
        pipelines.append({"pipeline": name, "notebook": nb, "board": board, "table": src, "column": col,
                          "molecules_missing": int((~cur.index.isin(t.index)).sum()),
                          "readings": {k: round(float(rr[g].mean()), 4) for k, g in groups.items()}})
    by = {p["notebook"]: p for p in pipelines}
    moves = []
    for a, b, what, glacier in MOVES:
        x, y = by[a], by[b]
        board = round(y["board"] - x["board"], 3)
        d = {k: round(y["readings"][k] - x["readings"][k], 4) for k in STRATA}
        forecast = round(FACTOR * d["annotated"], 4)
        moves.append({"change": what, "from": a, "to": b, "brings_in_glacier": glacier, "factor_fitted_on_it": (a, b) in FITTED_ON, "board": board,
                      "row": d["annotated"], "factor_times_row": forecast, "miss": round(board - forecast, 4), "moves": d})
    rest = [m for m in moves if not m["brings_in_glacier"]]
    rows, boards = np.array([m["row"] for m in rest]), np.array([m["board"] for m in rest])
    return {"what": "every move of the public board between the pipelines it scored, against the move of CASMI 2022 transfer's board-like MRR@25 "
                    "(pipeline/results/evaluation/scripts/board_moves.py)",
            "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "dataset": DATASET, "view": VIEW,
            "strata": {k: {"what": v, "molecules": int(groups[k].sum())} for k, v in STRATA.items()},
            "factor": FACTOR, "within": WITHIN, "noise": NOISE, "pipelines": pipelines, "moves": moves,
            "within_count": {"all_moves": int(sum(abs(m["miss"]) <= WITHIN for m in moves)), "moves": len(moves),
                             "not_bringing_in_glacier": int(sum(abs(m["miss"]) <= WITHIN for m in rest)), "of": len(rest),
                             "not_bringing_in_glacier_nor_fitted_on": int(sum(abs(m["miss"]) <= WITHIN for m in rest if not m["factor_fitted_on_it"])),
                             "of_those": int(sum(not m["factor_fitted_on_it"] for m in rest))},
            "largest_miss": {"not_bringing_in_glacier": round(float(max(abs(m["miss"]) for m in rest)), 4),
                             "bringing_in_glacier": [round(m["miss"], 4) for m in moves if m["brings_in_glacier"]]},
            "factor_through_zero_on_the_moves_not_bringing_in_glacier": round(float(rows @ boards / (rows @ rows)), 3)}


def markdown(rec: dict) -> str:
    s = rec["strata"]
    L = ["# The public board's moves against CASMI 2022 transfer's", "",
         f"{rec['date']}. Written by [`scripts/board_moves.py`](../scripts/board_moves.py) from [`board_moves.json`](board_moves.json). Every number is a reading",
         "already made on CASMI 2022 transfer (the external check), tabulated again: no weight of the pipeline was fitted or chosen on it here.",
         "The one number fitted below, the factor that fits six of the moves best, describes the moves and is used nowhere.", "",
         f"**The row** is AGENTS.md's: CASMI 2022 transfer's molecules the ranker never saw, reachable, with no reference spectrum left and an annotated answer "
         f"({s['annotated']['molecules']} molecules). Board-like MRR@25; a molecule a table lacks counts 0.", "",
         "## The eight moves", "",
         f"| change | board move | row move | {rec['factor']} × row | miss |", "|---|---:|---:|---:|---:|"]
    for m in rec["moves"]:
        name = f"{m['change']} ({m['from']} → {m['to']})"
        name = name + (" *" if m["factor_fitted_on_it"] else "")
        L.append(f"| {'**' + name + '**' if m['brings_in_glacier'] else name} | {m['board']:+.3f} | {m['row']:+.3f} | {m['factor_times_row']:+.3f} | "
                 f"{m['miss']:+.3f} |")
    w = rec["within_count"]
    g = rec["largest_miss"]["bringing_in_glacier"]
    small = sum(abs(m["board"]) < rec["noise"] for m in rec["moves"])
    out_of_sample = [m for m in rec["moves"] if not m["brings_in_glacier"] and not m["factor_fitted_on_it"]]
    tested = [m for m in out_of_sample if abs(m["board"]) >= rec["noise"]]
    checks = "; ".join("board {:+.3f}, forecast {:+.3f}".format(m["board"], m["factor_times_row"]) for m in tested)
    L += ["", "\\* a move the factor was fitted on: it was chosen on 13 November 2026 to fit the three moves of that day (versions 8 → 10, 8 → 9 and "
          "8 → 12; [joint_evidence.md](../../isomer_rank/joint_evidence.md)), and version 10 → 9 is the difference of two of them.", "",
          f"- **{w['not_bringing_in_glacier']} of the {w['of']} moves that do not bring GLACIER's simulations in follow {rec['factor']} of the row's gain within "
          f"{rec['within']}** (the largest miss {rec['largest_miss']['not_bringing_in_glacier']:.3f}; the factor that fits those {w['of']} best, through zero, "
          f"is {rec['factor_through_zero_on_the_moves_not_bringing_in_glacier']}). Most of that agreement is not a test: the factor was fitted on {w['of'] - w['of_those']} "
          f"of them, and of the other {w['of_those']} ({w['not_bringing_in_glacier_nor_fitted_on']} within {rec['within']}) "
          + (f"only {', '.join(m['from'] + ' → ' + m['to'] for m in tested)} moved the board by {rec['noise']} or more ({checks})" if tested else
             f"none moved the board by {rec['noise']} or more")
          + ". These moves include sim50 → sim67, a change in how much of GLACIER's simulations the ranker was trained on.",
          f"- **The two changes that brought GLACIER's simulations in moved the board much more than the row forecast**: the first ranker trained with them "
          f"(sim50) by {g[0]:+.3f} more, and GLACIER's term by {g[1]:+.3f} more. The row does not forecast such a change.",
          f"- **The board's noise.** The archive treats board differences under {rec['noise']} as noise (`legacy-pipeline/POLICY.md`); the public board scores "
          f"about 125 molecules, where one molecule moved from rank 2 to rank 1 is worth 0.004. {small} of the eight board moves are smaller than "
          f"{rec['noise']}: on those the board cannot tell the rule's forecast from no move at all.", "",
          "## The readings", "",
          "| pipeline | notebook | public board | " + " | ".join(f"{v['what']} ({v['molecules']})" for v in s.values()) + " |",
          "|---|---|---:|" + "---:|" * len(s)]
    for p in rec["pipelines"]:
        L.append(f"| {p['pipeline']} | {p['notebook']} | {p['board']:.3f} | " + " | ".join(f"{p['readings'][k]:.3f}" for k in s) + " |")
    short = {"annotated": "the row (172)", "pubchem_only": "PubChem-only (201)", "stratum": "the stratum (373)", "all": "every molecule (468)"}
    L += ["", "The moves on every stratum:", "", "| change | board | " + " | ".join(short[k] for k in s) + " |", "|---|---:|" + "---:|" * len(s)]
    for m in rec["moves"]:
        L.append(f"| {m['change']} | {m['board']:+.3f} | " + " | ".join(f"{m['moves'][k]:+.3f}" for k in s) + " |")
    mv = {m["change"]: m for m in rec["moves"]}
    g, lb = mv["GLACIER's term"], mv["λ 0.5 and b 70"]
    L += ["", f"- **PubChem-only answers.** λ 0.5 and b 70 gained {lb['moves']['pubchem_only']:+.3f} on the stratum's PubChem-only answers and the board "
          f"moved {lb['board']:+.3f}; GLACIER's term gained {g['moves']['pubchem_only']:+.3f} on them and the board moved {g['board']:+.3f}. A gain on the "
          "PubChem-only answers forecasts the board neither way: once the board went against it, once with it.",
          "- **Sources.** The places: `pipeline_readings/per_molecule.csv` (the sets ranker-fragments-analogues and ranker-glacier), `pipeline_readings/submitted_2026-11-11`, "
          "`-12` and `-13` (versions 3, 4, 8, 9 and 10), and [`places.csv`](places.csv) (versions 6 and 7, copied from the table at commit `ffa0997` and "
          "from the sim50 reading). The board: `pipeline/deploy/README.md`, \"Submissions\"."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", nargs="?", default="write", choices=("write", "extract"))
    ap.add_argument("--sim50", default=str(SIM50), help="extract: the sim50 reading's per-molecule table (default %(default)s)")
    a = ap.parse_args()
    if a.action == "extract":
        extract(a.sim50)
        return
    rec = build()
    (OUT / "board_moves.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    (OUT / "board_moves.md").write_text(markdown(rec))
    for m in rec["moves"]:
        print(f"{m['change']:52s} board {m['board']:+.3f} row {m['row']:+.3f} {rec['factor']} x row {m['factor_times_row']:+.3f} miss {m['miss']:+.3f}")


if __name__ == "__main__":
    main()
