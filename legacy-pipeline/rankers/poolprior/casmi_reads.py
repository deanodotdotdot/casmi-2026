"""The CASMI 2022 read of the poolprior candidates (results/benchmark/casmi2022/poolprior_rule.md): S (poolstruct), E
(poolevid) and B (poolprior) served on the CASMI query set, scored with the competition's scorer per group of
benchmark/casmi2022.py, and paired against S1's recorded read over the same molecules; S1's recorded submission is
re-scored and checked equal to its recorded per-molecule file before pairing. Writes
results/benchmark/casmi2022/poolprior_reads.{json,md} and <variant>_served.per_molecule.csv for the three new reads,
and appends the read to reads.log.

  .venv/bin/python -I rankers/poolprior/casmi_reads.py [--processes 8]
"""
from __future__ import annotations

import os
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import casmi2022 as CZ  # noqa: E402
from rankers.common import ROOT, git_commit  # noqa: E402

S1 = "merge_rerank_combined3_regroup_top300"
CANDIDATES = {"S": f"{S1}_poolstruct", "E": f"{S1}_poolevid", "B": f"{S1}_poolprior"}
MINE = ROOT / "build" / "rankers" / "poolprior" / "casmi" / "submissions"
FIRST = ("new", "new, would-be A", "new, would-be B")
DEV = {"S": {"new, would-be B": 0.035, "new, would-be A": 0.010}, "E": {"new, would-be B": 0.044, "new, would-be A": -0.135},
       "B": {"new, would-be B": 0.047, "new, would-be A": -0.101}}  # the dev readings the rule names (regrouped: the mean of kept and resampled)


def name_reading(p: dict, dev: float) -> str:
    lo, hi = p["ci95"]
    if lo <= 0 <= hi:
        return "vanishes"
    if lo <= dev <= hi:
        return "matches"
    if lo > dev:
        return "exceeds"
    return "falls short"


def scored(path: Path, answers: pd.DataFrame, processes: int) -> tuple[dict, pd.DataFrame]:
    from benchmark.scorer import score
    from predict.submission import read_submission
    s, per = score(read_submission(path), answers, slices=(), processes=processes)
    per = per.merge(answers, on="molecule_id", how="left")
    return s, per


def main() -> None:
    from benchmark.scorer import bootstrap_ci, paired_difference, summary
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--render", action="store_true", help="rewrite poolprior_reads.md from the saved poolprior_reads.json (no scoring, no log line)")
    a = ap.parse_args()
    if a.render:
        doc = json.loads((CZ.OUT / "poolprior_reads.json").read_text())
        (CZ.OUT / "poolprior_reads.md").write_text(markdown(doc))
        print((CZ.OUT / "poolprior_reads.md").read_text().splitlines()[-2])
        return
    t0 = time.time()
    answers = pd.read_parquet(CZ.ANSWERS)
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    groups = CZ.groups_of(answers)
    ordered = list(FIRST) + [g for g in groups if g not in FIRST]
    # S1's recorded read, re-scored and checked
    s1_sub = CZ.submission_path(S1, "served")
    s1_rec = pd.read_csv(CZ.OUT / f"{S1}_served.per_molecule.csv", dtype={"molecule_id": str})
    _, s1_per = scored(s1_sub, answers, a.processes)
    m = s1_per[["molecule_id", "rr"]].merge(s1_rec[["molecule_id", "rr"]], on="molecule_id", suffixes=("", "_recorded"))
    if len(m) != len(s1_rec) or not np.allclose(m["rr"], m["rr_recorded"]):
        raise SystemExit("S1's re-scored submission differs from its recorded per-molecule file")
    pers = {"S1": s1_per}
    reads, variants, timing = {}, {}, {}
    for short, variant in CANDIDATES.items():
        path = MINE / f"{variant}_served.csv"
        if not path.exists():
            raise SystemExit(f"{path} is missing: run the chain first")
        s, per = scored(path, answers, a.processes)
        per.to_csv(CZ.OUT / f"{variant}_served.per_molecule.csv", index=False)
        pers[short] = per
        rec = json.loads(path.with_suffix(".json").read_text())
        variants[short] = {"variant": variant, "model": rec["variant"]["rerank"]["model"], "submission": rec["variant"]["submission"][:80],
                           "scorers": rec["variant"]["rerank"]["extra"], "kaggle": rec["variant"]["kaggle"], "submission_csv": str(path.relative_to(ROOT)),
                           "submission_md5": hashlib.md5(path.read_bytes()).hexdigest()}
        timing[short] = {"total_s": rec["total_s"], "rerank": rec["stages_s"].get("rerank"), "n_molecules": rec["n_molecules"], "guesses_mean": rec["guesses_mean"]}
    for short in ("S1",) + tuple(CANDIDATES):
        per = pers[short]
        out = {}
        for name in ordered:
            ids = set(answers.loc[groups[name], "molecule_id"])
            sub = per[per["molecule_id"].isin(ids)]
            if len(sub) == 0:
                continue
            g = summary(sub)
            g["mrr_ci95"] = list(bootstrap_ci(sub["rr"].to_numpy()))
            out[name] = g
        reads[short] = out
    paired = {}
    for short in CANDIDATES:
        paired[short] = {}
        for name in ordered:
            ids = set(answers.loc[groups[name], "molecule_id"])
            x, y = pers[short][pers[short]["molecule_id"].isin(ids)], pers["S1"][pers["S1"]["molecule_id"].isin(ids)]
            if len(x):
                paired[short][name] = paired_difference(x, y)
    named = {short: {name: {"dev": DEV[short][name], "casmi": paired[short][name]["difference"], "ci95": paired[short][name]["ci95"],
                            "reading": name_reading(paired[short][name], DEV[short][name])} for name in DEV[short]} for short in CANDIDATES}
    doc = {"rule": "results/benchmark/casmi2022/poolprior_rule.md", "condition": "served", "control": {"variant": S1, "recorded_read": str((CZ.OUT / f"{S1}_served.per_molecule.csv").relative_to(ROOT)),
                                                                                                        "rescored_equal": True, "submission_md5": hashlib.md5(s1_sub.read_bytes()).hexdigest()},
           "candidates": variants, "timing": timing, "groups_first": list(FIRST), "reads": reads, "paired_against_S1": paired, "named": named,
           "answers": str(CZ.ANSWERS.relative_to(ROOT)), "git_commit": git_commit(), "seconds": round(time.time() - t0, 1), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (CZ.OUT / "poolprior_reads.json").write_text(json.dumps(doc, indent=1) + "\n")
    (CZ.OUT / "poolprior_reads.md").write_text(markdown(doc))
    with open(CZ.OUT / "reads.log", "a") as f:
        f.write(f"{doc['finished_utc']}\t{doc['git_commit']}\tthe read of poolprior_rule.md: S (poolstruct), E (poolevid) and B (poolprior) served on the 496 molecules of "
                f"build/rankers/casmi2022/queries.parquet through predict/run.py (build/rankers/poolprior/casmi/chain.sh), paired against S1's recorded served read "
                f"(re-scored and checked equal); one run per model\tresults/benchmark/casmi2022/poolprior_reads.{{json,md}}, "
                f"{', '.join(v + '_served.per_molecule.csv' for v in CANDIDATES.values())}\n")
    print((CZ.OUT / "poolprior_reads.md").read_text())


def markdown(doc: dict) -> str:
    short = {"S1": "S1", "S": "S: poolstruct", "E": "E: poolevid", "B": "B: poolprior"}
    cols = ["S1", "S", "E", "B"]
    lines = ["# CASMI 2022: the poolprior candidates against S1 (`rankers/poolprior/casmi_reads.py`; the rule `poolprior_rule.md`)", "",
             f"Code {doc['git_commit']}; condition `served`; MRR@25 [95 % bootstrap] / hit@1 / hit@25 / formula of the top guess. S1 is its recorded read "
             f"(re-scored, equal). The first three groups are the rule's.", "",
             "| group | n | " + " | ".join(short[c] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for name in doc["reads"]["S1"]:
        cells = []
        for c in cols:
            g = doc["reads"][c].get(name)
            cells.append("" if g is None else f"{g['mrr']:.3f} [{g['mrr_ci95'][0]:.3f}, {g['mrr_ci95'][1]:.3f}] / {g['hit@1']:.3f} / {g['hit@25']:.3f} / {g['formula_top1']:.3f}")
        lines.append(f"| {name} | {doc['reads']['S1'][name]['n']} | " + " | ".join(cells) + " |")
    lines += ["", "Paired differences against S1 over the same molecules (difference [95 %], share of resamples above 0):", "",
              "| group | n | S - S1 | E - S1 | B - S1 |", "|---|---|---|---|---|"]
    for name in doc["reads"]["S1"]:
        cells = []
        for c in ("S", "E", "B"):
            p = doc["paired_against_S1"][c].get(name)
            cells.append("" if p is None else f"{p['difference']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] {p['share_positive']:.3f}")
        n = doc["paired_against_S1"]["S"].get(name, {}).get("n", "")
        lines.append(f"| {name} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "The structure prior's CASMI reading against its dev gain (the rule's naming):", "", "| candidate | group | dev | CASMI [95 %] | reading |", "|---|---|---|---|---|"]
    for c, by in doc["named"].items():
        for name, v in by.items():
            lines.append(f"| {short[c]} | {name} | {v['dev']:+.3f} | {v['casmi']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | **{v['reading']}** |")
    lines += ["", "Timing (`build/rankers/poolprior/casmi/submissions/<variant>_served.json`, 496 molecules, 12 processes): " +
              "; ".join(f"{short[c]} {t['total_s']} s (GLACIER {t['rerank']['extra_glacier_s']} s, all cached; {doc['candidates'][c]['scorers'][-1]} "
                        f"{t['rerank'].get('extra_' + doc['candidates'][c]['scorers'][-1] + '_s')} s)" for c, t in doc["timing"].items()), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
