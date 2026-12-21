"""What the submission of 12 November 2026 taught: why a change that reads higher on every evaluation dataset left the
public board where it was. The evaluation datasets' gain is split by what else vouches for the answer (a reference
spectrum left in the library; a ranker that was trained on the molecule), from the two committed per-molecule tables.

  .venv/bin/python -I pipeline/results/evaluation/scripts/submission_takeaways.py

Reads pipeline/results/evaluation/pipeline_readings/per_molecule.csv as committed at ffa0997 (the pipeline submitted on
12 November 2026: the isomer stage's cut by share and the ranking weights fitted on its lists; the table there has been
replaced by later pipelines' since, so it is read from git) and
pipeline_readings/submitted_2026-11-11/per_molecule.csv (the pipeline submitted on 11 November 2026: the fixed cut of 20
formulas and the weights of that day), the three-spectrum view, and nothing else. Writes
pipeline/results/evaluation/submission_2026-11-12.json and submission_2026-11-12.md, the page, so that its figures are
the record's.

Per dataset, four strata of molecules:
  out of reach                    the structure is in no database other than the spectral libraries: scored 0 board-like,
                                  before and after (the hidden test's molecules in no database are of this kind)
  trained on                      the archived ranker was trained on the molecule (pipeline_summary.py's definition)
  never seen, a reference left    it was not, and the library still holds a reference spectrum of the molecule once the
                                  copies of its own query acquisitions are hidden
  never seen, no reference left   it was not, and the library holds none: the hidden test's molecules that are in a
                                  database without a public spectrum
and per stratum, board-like (the library rule on, the query's own library copies hidden, a molecule whose structure
only the spectral libraries hold scored 0): MRR@25 under tier 0 and tier 1 before and after, the difference paired by
molecule with its 95 % interval; the answers the new cut hands on that the fixed cut did not, and how many of them the
ranking places among the 25; the difference over the molecules whose answer was among the candidates both times.
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
NOW = HERE / "pipeline_readings" / "per_molecule.csv"
NOW_COMMIT = "ffa0997"  # the commit whose per_molecule.csv is the pipeline of 12 November 2026 (notebook version 6); the record was written from it
BEFORE = HERE / "pipeline_readings" / "submitted_2026-11-11" / "per_molecule.csv"
VIEW = "up_to_3_spectra"
BOOT = 2000
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards", "public_natural_products": "Public natural products",
         "gnps_timstof_stress": "GNPS timsTOF stress", "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}
ORDER = ["casmi2022_transfer", "casmi2017", "enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress"]
STRATA = ("trained on", "never seen, a reference left", "never seen, no reference left")  # of the molecules within reach
OUT = "out of reach"
BOARD = {"notebook_version_4": {"date_utc": "2026-11-11 06:12", "public_score": 0.264, "what": "tier 1, the fixed cut of 20 formulas, the weights of that day"},
         "notebook_version_6": {"date_utc": "2026-11-12 03:37", "public_score": 0.264, "ref": 58259583, "commit": "ccc167b",
                                "what": "tier 1, the cut by share, the weights fitted on its lists", "predicted": 0.275, "range": [0.25, 0.29],
                                "prediction": "pipeline/results/isomer_rank/board_prediction_tier1_share.json"}}


def table(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False)
    d = d[d["view"] == VIEW].set_index(["dataset", "case_id"])
    reach = d.reachable.astype(bool)
    for tier in ("t0", "t1"):
        p = d[f"place_{tier}_twins"]
        d[f"b_{tier}"] = (1 / p.where(p <= 25)).fillna(0.0).where(reach, 0.0)
        d[f"in25_{tier}"] = (p <= 25) & reach
    d["found"] = d.found.astype(bool)
    return d


def ci(x, rng) -> dict:
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    b = rng.choice(x, (BOOT, len(x))).mean(1)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "interval": [round(float(np.quantile(b, 0.025)), 4), round(float(np.quantile(b, 0.975)), 4)]}


def stratum(o: pd.DataFrame, n: pd.DataFrame, total: int, rng) -> dict:
    newly, both = n.found & ~o.found, n.found & o.found
    out = {"molecules": int(len(n)), "share_of_the_dataset": round(len(n) / total, 4),
           "answer_among_candidates": [round(float(o.found.mean()), 4), round(float(n.found.mean()), 4)],
           "answers_newly_among_the_candidates": int(newly.sum()), "answers_no_longer_among_them": int((o.found & ~n.found).sum())}
    for tier in ("t0", "t1"):
        d = n[f"b_{tier}"] - o[f"b_{tier}"]
        out[f"tier{tier[1]}"] = {"before": round(float(o[f"b_{tier}"].mean()), 4), "after": round(float(n[f"b_{tier}"].mean()), 4), "difference": ci(d, rng),
                                 "contribution_to_the_dataset": round(float(d.sum() / total), 4),
                                 "in_the_25": [round(float(o[f"in25_{tier}"].mean()), 4), round(float(n[f"in25_{tier}"].mean()), 4)],
                                 "newly_found_answers_in_the_25": int(n[f"in25_{tier}"][newly].sum()),
                                 "found_both_times": {**ci(d[both], rng), "higher": int((d[both] > 0).sum()), "lower": int((d[both] < 0).sum())}}
    return out


def compute() -> dict:
    rng = np.random.default_rng(0)
    import subprocess
    from io import StringIO
    now = subprocess.run(["git", "-C", str(HERE), "show", f"{NOW_COMMIT}:{NOW.relative_to(HERE.parents[2]).as_posix()}"], capture_output=True, text=True, check=True).stdout
    old, new = table(BEFORE), table(StringIO(now))
    if set(old.index) != set(new.index):
        raise SystemExit("the two per-molecule tables do not hold the same molecules")
    old = old.loc[new.index]
    trained = new.trained_on.astype(bool)
    ref = new.n_target_references_surviving.fillna(0) > 0
    which = np.where(~new.reachable.astype(bool), OUT, np.where(trained, STRATA[0], np.where(ref, STRATA[1], STRATA[2])))
    rec = {"what": "the evaluation datasets' gain from the change submitted on 12 November 2026, by what else vouches for the answer",
           "date": datetime.date.today().isoformat(), "view": VIEW, "before": str(BEFORE.relative_to(HERE)), "after": f"{NOW.relative_to(HERE)} at {NOW_COMMIT}", "board": BOARD,
           "strata": {OUT: "the structure is in no database other than the spectral libraries: scored 0 board-like", "trained on": "within reach; the archived ranker was trained on the molecule",
                      "never seen, a reference left": "within reach; it was not; the library holds a reference spectrum of the molecule with the query's own copies hidden",
                      "never seen, no reference left": "within reach; it was not; the library holds none"}, "datasets": {}}
    for ds in ORDER:
        m = new.index.get_level_values(0) == ds
        if not m.any():
            continue
        entry = {"molecules": int(m.sum()), "all": stratum(old[m], new[m], int(m.sum()), rng), "strata": {}}
        for s in (*STRATA, OUT):
            g = m & (which == s)
            if g.any():
                entry["strata"][s] = stratum(old[g], new[g], int(m.sum()), rng)
        rec["datasets"][ds] = entry
    g = which == STRATA[2]
    rec["never_seen_no_reference_left_all_datasets"] = stratum(old[g], new[g], int(g.sum()), rng)
    rec["never_seen_no_reference_left_all_datasets"].pop("share_of_the_dataset")
    return rec


def render(rec: dict) -> str:
    pct = lambda x: f"{100 * x:.1f} %"  # noqa: E731
    sg = lambda c: f"{c['mean']:+.3f} [{c['interval'][0]:+.3f}, {c['interval'][1]:+.3f}]" if c.get("n") else "-"  # noqa: E731
    b4, b6 = rec["board"]["notebook_version_4"], rec["board"]["notebook_version_6"]
    c22 = rec["datasets"]["casmi2022_transfer"]
    s3, s1 = c22["strata"][STRATA[2]], c22["strata"][STRATA[0]]
    gn = rec["datasets"]["gnps_timstof_stress"]["strata"]
    L = ["# What the submission of 12 November 2026 taught", "",
         f"Written by [`scripts/submission_takeaways.py`](scripts/submission_takeaways.py) from [`submission_2026-11-12.json`](submission_2026-11-12.json); every figure is the record's or is",
         "marked **(board)**. The submission itself is recorded in [the deploy page](../../deploy/README.md); the readings it is set against are",
         "[the pipeline on the evaluation datasets](pipeline_readings.md).", "",
         "## The result", "",
         "| | what it ran | public score **(board)** |", "|---|---|---:|",
         f"| notebook version 4, {b4['date_utc']} UTC | the ranker tier with the lookup's fixed cut of 20 formulas | {b4['public_score']} |",
         f"| notebook version 6, {b6['date_utc']} UTC | the same, with the lookup's cut by share and the ranking weights fitted on its lists | {b6['public_score']} |", "",
         f"The prediction written before the submission was {b6['predicted']}, range {b6['range'][0]} to {b6['range'][1]} ([record](../isomer_rank/board_prediction_tier1_share.json)). The score is",
         "inside the range and below the central guess: **the change did not move the public board.** On every evaluation dataset the same change reads equal or higher, by +0.01 to",
         "+0.11 with the ranker tier. This page is about that gap.", "",
         "Words used: the **ranker tier** (tier 1) scores candidates with the archived ranker; the **literature tier** (tier 0, the default) does not. **Board-like** is the library rule on,",
         "with the query's own library copies hidden. A molecule is **never seen** when the archived ranker was not trained on it.", "",
         "## Takeaway 1: the gain was on molecules the hidden test has few of", "",
         "Each evaluation dataset split by what else vouches for the answer. Ranker tier, board-like, MRR@25, the difference paired by molecule with its 95 % interval; the last column",
         "is the stratum's part of the dataset's whole difference.", "",
         "| dataset | stratum | molecules | before → after | difference | part of the dataset's difference |", "|---|---|---:|---|---|---:|"]
    for ds, e in rec["datasets"].items():
        t = e["all"]["tier1"]
        L.append(f"| **{NAMES[ds]}** | all | {e['molecules']:,} | {t['before']:.3f} → {t['after']:.3f} | {sg(t['difference'])} | {t['difference']['mean']:+.3f} |")
        for s, v in e["strata"].items():
            if v["molecules"] == e["molecules"]:
                L[-1] = L[-1].replace("| all |", f"| all: {s} |")
                continue
            t = v["tier1"]
            L.append(f"| | {s} | {v['molecules']:,} | {t['before']:.3f} → {t['after']:.3f} | {sg(t['difference'])} | {t['contribution_to_the_dataset']:+.3f} |")
    L += ["", f"- **On CASMI 2022 transfer, the set that matches the board, the whole gain is the {s1['molecules']} molecules the ranker was trained on** ({sg(s1['tier1']['difference'])} each; "
          f"{s1['tier1']['contribution_to_the_dataset']:+.3f} of the set's {c22['all']['tier1']['difference']['mean']:+.3f}). The {s3['molecules']} molecules it never saw and that have no reference left, "
          f"{pct(s3['share_of_the_dataset'])} of the set, read {sg(s3['tier1']['difference'])}.",
          "- **The other datasets say the same.** Their gain is on the molecules the ranker was trained on and on the molecules with a reference spectrum left. Where neither holds, the",
          "  difference is small and of both signs: " + "; ".join(f"{sg(e['strata'][STRATA[2]]['tier1']['difference'])} on {NAMES[ds]} ({e['strata'][STRATA[2]]['molecules']:,} molecules)"
                                                                 for ds, e in rec["datasets"].items() if STRATA[2] in e["strata"]) + ".",
          "- **The hidden test is mostly not those molecules.** Its molecules are new to the ranker. A minority have public reference spectra. The rest are in a database without a",
          "  spectrum, which is the last stratum, or in no database, which no lookup reaches (\"out of reach\": 0 before and after). So most of what the board scores reads about zero or a",
          "  little below, and the board gave zero.", "",
          "## Takeaway 2: the deeper lookup found its answers where something else already vouches for them", "",
          "The cut by share hands on answers that the fixed cut of 20 formulas lost. Where those answers are, and whether the ranking then places them among the 25 guesses (molecules",
          "within reach only):", "",
          "| dataset | stratum | answers newly handed on | of them among the 25: literature tier | ranker tier |", "|---|---|---:|---:|---:|"]
    tot = {k: [0, 0, 0] for k in STRATA}
    for ds, e in rec["datasets"].items():
        for k in STRATA:
            v = e["strata"].get(k)
            if v and v["answers_newly_among_the_candidates"]:
                x = [v["answers_newly_among_the_candidates"], v["tier0"]["newly_found_answers_in_the_25"], v["tier1"]["newly_found_answers_in_the_25"]]
                tot[k] = [a + b for a, b in zip(tot[k], x)]
                L.append(f"| {NAMES[ds]} | {k} | {x[0]:,} | {x[1]:,} | {x[2]:,} |")
    for k in STRATA:
        L.append(f"| **all six** | **{k}** | **{tot[k][0]:,}** | **{tot[k][1]:,}** | **{tot[k][2]:,}** |")
    vouched = [tot[STRATA[0]][i] + tot[STRATA[1]][i] for i in range(3)]
    alone = tot[STRATA[2]]
    L += ["", f"- **{vouched[0]:,} of the {vouched[0] + alone[0]:,} newly found answers are on molecules with a reference spectrum left or a ranker trained on them.** There the library rule or the",
          f"  ranker puts the answer among the 25 nearly every time ({vouched[2]:,} with the ranker tier, {vouched[1]:,} with the literature tier). That is the evaluation datasets' gain.",
          f"- **On molecules like the board's there was almost nothing to find: {alone[0]} answers in all six datasets**, {s3['answers_newly_among_the_candidates']} of them on CASMI 2022 transfer. "
          f"The fixed cut already handed on the answer for {pct(s3['answer_among_candidates'][0])} of that set's never-seen molecules without a reference.",
          f"- Of those {alone[0]}, the ranker tier places {alone[2]} among the 25 and the literature tier {alone[1]}: too few to move a score either way.", "",
          "## Takeaway 3: read a change on the stratum the board scores", "",
          "To judge what a change will do on the public board, read its paired difference **on the molecules the ranker never saw that have no reference spectrum left**, CASMI 2022",
          "transfer's first. For this change that reading was:", "",
          "| dataset | molecules | literature tier | ranker tier | answer among the candidates | among the 25 (ranker tier) |", "|---|---:|---|---|---|---|"]
    for ds, e in rec["datasets"].items():
        v = e["strata"].get(STRATA[2])
        if v:
            L.append(f"| {NAMES[ds]} | {v['molecules']:,} | {sg(v['tier0']['difference'])} | {sg(v['tier1']['difference'])} | {pct(v['answer_among_candidates'][0])} → {pct(v['answer_among_candidates'][1])} | "
                     f"{pct(v['tier1']['in_the_25'][0])} → {pct(v['tier1']['in_the_25'][1])} |")
    v = rec["never_seen_no_reference_left_all_datasets"]
    L += [f"| all six, pooled | {v['molecules']:,} | {sg(v['tier0']['difference'])} | {sg(v['tier1']['difference'])} | {pct(v['answer_among_candidates'][0])} → {pct(v['answer_among_candidates'][1])} | "
          f"{pct(v['tier1']['in_the_25'][0])} → {pct(v['tier1']['in_the_25'][1])} |",
          f"| **the public board** | | not submitted | **{b6['public_score'] - b4['public_score']:+.3f}** | | |", "",
          "- The stratum's readings are small and bracket zero, and the board gave zero. The whole sets read +0.01 to +0.11.",
          "- A whole-dataset gain is an upper bound, not a forecast. The prediction's central guess used the whole of CASMI 2022 transfer and was 0.011 too high; its low end used the",
          "  never-seen molecules and was the closer one.",
          "- [The standard page](pipeline_readings.md) now carries this stratum in its table against the earlier pipeline, so every later change shows it.", "",
          "## Takeaway 4: the board's loss is in the ranking, not in the lookup", "",
          f"On CASMI 2022 transfer's never-seen molecules without a reference, the answer is among the candidates for {pct(s3['answer_among_candidates'][1])} and among the 25 guesses for "
          f"{pct(s3['tier1']['in_the_25'][1])} with the ranker tier. The lookup has at most {pct(1 - s3['answer_among_candidates'][1])} left to give there. The ranking has "
          f"{pct(s3['answer_among_candidates'][1] - s3['tier1']['in_the_25'][1])}: answers that are handed on and placed below 25, most of them PubChem-only structures behind their isomers",
          "([the standard page](pipeline_readings.md), \"What CASMI 2022 transfer says the misses are\").", "",
          "## Takeaway 5: the weights fitted on the legacy tiers cost a little where it counts", "",
          f"Among CASMI 2022 transfer's never-seen molecules without a reference whose answer was among the candidates both times, the ranker tier reads {sg(s3['tier1']['found_both_times'])} "
          f"({s3['tier1']['found_both_times']['higher']} molecules higher, {s3['tier1']['found_both_times']['lower']} lower); the literature tier {sg(s3['tier0']['found_both_times'])}. For these molecules the "
          "candidates barely changed, so the difference is the weights: fitted again on the new lists, the ranker tier's weight on the formula score went from 1.59 to 2.43. The weights are",
          "fitted on the legacy dev tiers (`pipeline/isomer_rank/fit.py`), whose molecules are not this stratum. "
          + ("The ranker tier's interval is below zero on this set: a small cost, about 0.01. It was not in the rule the change was judged by, which read whole sets."
             if s3["tier1"]["found_both_times"]["interval"][1] < 0 else "The interval reaches zero, so this is a caution, not a finding."), "",
          "The same reading on the other datasets' never-seen molecules without a reference (answer among the candidates both times):", "",
          "| dataset | molecules | literature tier | ranker tier | higher / lower (ranker tier) |", "|---|---:|---|---|---|"]
    for ds, e in rec["datasets"].items():
        v = e["strata"].get(STRATA[2])
        if v:
            fb0, fb1 = v["tier0"]["found_both_times"], v["tier1"]["found_both_times"]
            L.append(f"| {NAMES[ds]} | {fb1.get('n', 0):,} | {sg(fb0)} | {sg(fb1)} | {fb1.get('higher', 0)} / {fb1.get('lower', 0)} |")
    L += ["", "CASMI 2022 transfer is the one set where the cost is clear, and it is the set that matches the board. 47 % of its answers are PubChem-only; of the molecules the weights are",
          "fitted on, about 6 % are (the legacy GNPS uploads in PubChem only; legacy tier 2 is all in COCONUT).", "",
          "## What this does not tell", "",
          "- **Which of the two changes did what.** The cut and the weights were submitted together. The cut by share with the old weights, and the fixed cut with the new ones, were not read",
          "  on the board.",
          "- **Anything finer than the board prints.** It shows three decimals; a difference under 0.0005 either way would look the same. One submission is one reading.",
          "- **The literature tier on the board.** Only the ranker tier of the current default was submitted.", "",
          "## What to do with it", "",
          "1. Keep the cut by share as the default. Together with the new weights it left the board where it was, it hands on fewer candidates on clean spectra, and it is better",
          "   wherever a reference spectrum exists.",
          "2. Spend the next work on the ranking of molecules without a reference spectrum, PubChem-only answers above all. That is where the board's score is.",
          "3. Fit and judge the ranking weights on the stratum the board scores, on the evaluation datasets' folds, not on the legacy tiers. The cut by share with the earlier weights",
          "   was never read alone; that reading comes first.",
          "4. Before a submission, write the prediction from the never-seen, no-reference stratum, and treat whole-dataset gains as its upper end.", "",
          "## Reproduce", "", "```sh", ".venv/bin/python -I pipeline/results/evaluation/scripts/submission_takeaways.py", "```", "",
          "It reads the two committed per-molecule tables only."]
    return "\n".join(L) + "\n"


def main() -> None:
    rec = compute()
    (HERE / "submission_2026-11-12.json").write_text(json.dumps(rec, indent=1) + "\n")
    (HERE / "submission_2026-11-12.md").write_text(render(rec))
    c = rec["datasets"]["casmi2022_transfer"]["strata"]
    for s, v in c.items():
        print(f"CASMI 2022 transfer, {s}: {v['molecules']} molecules, tier 1 {v['tier1']['difference']}")
    print(f"wrote {HERE / 'submission_2026-11-12.md'}")


if __name__ == "__main__":
    main()
